# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""cherrypick.m and aggregate.m: write selected equations of a model (with the unrolled expectation terms) into ``.inc``
files and put such folders together into a new ``.mod`` file.  Ports cherrypick.m, aggregate.m,
get_equation_number_by_tag.m, get_lhs_and_rhs.m, get_variables_and_parameters_in_equation.m,
get_variables_and_parameters_in_expression.m, remove_aux_variables_from_expression.m, set_exogenous_variables_for_simulation.m
and (through :mod:`pydyn.pac`) write_expectations.m and write_pac_mce_expectations.m.  Relative folders are relative to the
folder of the ``.mod`` file, Dynare's current folder."""
from __future__ import annotations

import json as _json
import re
import shutil
from pathlib import Path

import numpy as np

from .. import pac as _pac
from .. import reflapack
from ..matlab import Cell, MatlabError, Struct, farr
from ..submodels import StructArray
from ..dynare_bugs import dynare_bug
from .context import Context

_FUNCTIONS = {"log", "log10", "ln", "exp", "sqrt", "abs", "sign", "sin", "cos", "tan", "asin", "acos", "atan", "min",
              "max", "normcdf", "normpdf", "erf", "diff", "adl"}
_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


class _Stop(Exception):
    """An error inside the loop over the equations: Dynare prints it, deletes model.inc and returns."""


def _union(*lists):
    out = set()
    for x in lists:
        out.update(x)
    return sorted(out)


def variables_in_expression(expr):
    """get_variables_and_parameters_in_expression.m: the words of an expression that are not numbers or functions."""
    if isinstance(expr, (list, tuple)):
        return [w for e in expr for w in variables_in_expression(e)]
    return [w for w in re.split(r"[-+*/^(),\n\t ]", expr)
            if w and w not in _FUNCTIONS and not all(c.isdigit() or c in _PUNCT for c in w)]


def _in_equation(model, lhs, rhs):
    """get_variables_and_parameters_in_equation.m: sorted parameters, endogenous and exogenous variables."""
    words = set(variables_in_expression(rhs)) | set(variables_in_expression(lhs))
    return (sorted(words & set(model.param_names)), sorted(words & set(model.endo_names)),
            sorted(words & set(model.exo_names)))


def _word_replace(text, old, new):
    return re.sub(rf"\b{re.escape(old)}\b", lambda _: new, text)


def _drop_residual(rhs, name):
    """``rhs`` without the residual ``name`` (the corrected removal): the whole word only, with its sign where it is a term
    of a sum, and 0 where it is a factor or an argument."""
    word = rf"\b{re.escape(name)}\b"
    end = r"(?=\s*(?:[-+)]|$))"                                          # what may follow a complete term
    rhs = re.sub(rf"(?<=[\w)])\s*[-+]\s*{word}{end}", "", rhs)        # ... + res
    rhs = re.sub(rf"^\s*\+?\s*{word}\s*(?:\+\s*|(?=-))", "", rhs)     # res + ...
    return re.sub(word, "0", rhs)


def _num(v):
    """num2str(v, 16)."""
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return f"{v:.16g}"


def _folder(ws):
    return ws.model.json_dir.parents[2]


def _path(ws, name):
    p = Path(name)
    return p if p.is_absolute() else _folder(ws) / p


def _text(x):
    return str(x.items[0]) if isinstance(x, Cell) else str(x)


def _int(v):
    return int(np.asarray(farr(v), float).reshape(-1)[0])


def _retag(line, wanted, keep_tags):
    """The tag line of an equation with the name tag ``wanted``; without ``keep_tags``, aggregate.m's rule."""
    found = re.search(r"name='([^']*)'" if keep_tags else r"name='(\w*)'", line)
    if not found:
        return f"[{wanted}, {line[line.index('[') + 1:]}" if keep_tags else f"[{wanted}]"
    return line.replace(found.group(0), wanted)


def _remove_aux(model, expression):
    """remove_aux_variables_from_expression.m."""
    raw = model.raw
    words = set(re.findall(r"\b\w+\b", expression)) - set(model.param_names) - set(model.exo_names)

    def number(w):
        try:
            float(w)
        except ValueError:
            return False
        return True

    words = sorted(w for w in words if not number(w) and w not in ("diff", "log", "exp"))
    endo = list(model.endo_names)
    aux = {a["endo_index"]: a for a in raw.get("aux_vars", [])}
    for w in words:
        if w not in endo or endo.index(w) + 1 <= raw["orig_endo_nbr"]:
            continue
        expression = _word_replace(expression, w, aux[endo.index(w) + 1]["orig_expr"])
    return expression


class _Cherry:
    def __init__(self, ws, noresids, json, substitutetarget, donotpicktarget):
        self.ws, self.model = ws, ws.model
        self.noresids, self.json = noresids, json
        self.substitute, self.donotpick = substitutetarget, donotpicktarget
        ws.pull()
        self.M = ws.load_partitions()
        ep = self.M.get("exo_partitions")
        self.simulation_exos = None                       # M_.simulation_exo_names
        if isinstance(ep, Struct) and "used" in ep:
            self.simulation_exos = {n for n, u in zip(self.model.exo_names, ep["used"].items)
                                    if str(u).lower() != "estimationonly"}
        eqs = json["model"]
        self.eqs = [eqs] if isinstance(eqs, dict) else list(eqs)
        self.auxlhs = self.growth = None                  # as in Dynare, these persist from equation to equation
        self.plist, self.elist, self.xlist = [], [], []

    # -- the model
    def pac(self, name):
        self.ws._ensure_submodels("M_.pac.")
        self.M = self.ws.M_
        try:
            return self.M["pac"][name]
        except (KeyError, TypeError):
            raise _Stop(f"reference to non-existent field '{name}'") from None

    def lhs_of(self, aux_id):
        """M_.lhs{aux_id}."""
        return self.model.raw["model"][aux_id - 1]["lhs"]

    def number(self, tag):
        for i, e in enumerate(self.eqs):
            if (e.get("tags") or {}).get("name") == tag:
                return i
        from .parse import get_equations_by_tags
        get_equations_by_tags(self.eqs, "name", tag)          # raises Dynare's message
        raise _Stop(f"There is no equation named {tag}")

    def expectations(self, name, kind, aggregate=True):
        self.ws._ensure_submodels(f"M_.{'pac' if kind == 'pac' else 'var_expectation'}.")
        self.M = self.ws.M_
        return _pac.write_expectations(self.ws._pac_context(), name, kind, False, two_outputs=kind == "pac",
                                       aggregate=aggregate)

    # -- one equation
    def equation(self, tag, out):
        rhs = None
        k = self.number(tag)
        entry = self.eqs[k]
        lhs_expression, RHS = entry["lhs"], entry["rhs"]
        pnames, enames, xnames = _in_equation(self.model, lhs_expression, RHS)
        LHS = variables_in_expression(lhs_expression)
        enames = _union(enames, LHS)
        if len(LHS) > 1:
            raise _Stop("Expressions with more than one variable on the LHS are not allowed.")
        rename = (entry.get("tags") or {}).get("rename")
        if rename is not None:
            for pair in rename.split(","):
                parts = pair.split("->")
                if len(parts) < 2:
                    raise _Stop("index (2): out of bound 1")
                old, new = parts[0], parts[1]
                lhs_expression = _word_replace(lhs_expression, old, new)
                RHS = _word_replace(RHS, old, new)
                enames = [new if n == old else n for n in enames]
                xnames = [new if n == old else n for n in xnames]
        if self.noresids and self.simulation_exos is not None:
            drop = [x for x in xnames if x not in self.simulation_exos]
            if len(drop) > 1:
                raise _Stop(f"Cannot remove more than one exogenous variable in an equation ({tag}).")
            if drop:
                right = _drop_residual(RHS, drop[0])
                text = re.sub(rf" *\+ *{drop[0]}", "", RHS).replace(drop[0], "")    # as Dynare: no word boundaries
                replicate = Context(self.ws).replicate_bugs
                if right.replace(" ", "") != text.replace(" ", ""):
                    replicate = dynare_bug("residual-removed-as-text", replicate, self.ws.model)
                RHS = text if replicate else right
                xnames = sorted(set(xnames) - set(drop))
        found = {}
        for key, word in (("var", "var_expectation"), ("pac", "pac_expectation"), ("tar", "pac_target_nonstationary")):
            found[key] = re.findall(rf"{word}\(model_name = (\w+)\)", RHS)
            if len(found[key]) > 1:
                raise _Stop(f"more than one {word} term in an equation")
        isvar, ispac, istar = (found[k_][0] if found[k_] else None for k_ in ("var", "pac", "tar"))
        if isvar:
            rhs, _ = self.expectations(isvar, "var")
            self.auxlhs = f"{tag}_VE"
            RHS = RHS.replace(f"var_expectation(model_name = {isvar})", self.auxlhs)
        components = None
        if ispac:
            pm = self.pac(ispac)
            components = pm["components"].elems if isinstance(pm.get("components"), StructArray) else None
            rhs, self.growth = self.expectations(ispac, "pac", aggregate=components is None)
            term = f"pac_expectation(model_name = {ispac})"
            if rhs:
                if isinstance(rhs, list):
                    if not isinstance(self.growth, list):
                        raise _Stop("'{' undefined for arguments of type 'char'")
                    self.auxlhs, total = [], ""
                    for c, g in zip(components, self.growth):
                        line = self.lhs_of(_int(c["aux_id"]))
                        self.auxlhs.append(line)
                        coeff = _text(c["coeff_str"])
                        if g:
                            line = f"{line}+{g}"
                        if coeff != "1":
                            line = f"{coeff}*({line})" if g else f"{coeff}*{line}"
                        total = line if not total else f"{total}+{line}"
                    RHS = RHS.replace(term, total)
                else:
                    self.auxlhs = self.lhs_of(_int(pm["aux_id"]))
                    RHS = RHS.replace(term, f"{self.auxlhs}+{self.growth}" if self.growth else self.auxlhs)
            else:
                rhs = self.mce(ispac, pm, components)
                RHS = RHS.replace(term, self.mce_term(components))
        if istar:
            if not ispac:
                raise _Stop("'ispac' undefined")
            pm = self.pac(ispac)
            call = f"pac_target_nonstationary(model_name = {ispac})"
            if self.substitute:
                RHS = RHS.replace(call, self.target_expression(pm, components))
            else:
                target = self.model.endo_names[int(np.asarray(farr(pm["ec"]["vars"])).ravel()[
                    np.asarray(farr(pm["ec"]["istarget"])).ravel().astype(bool)][0]) - 1]
                if not self.donotpick:
                    if isinstance(self.auxlhs, str) or isinstance(rhs, str):
                        raise _Stop("matrix cannot be indexed with {")
                    self.auxlhs = list(self.auxlhs or []) + [target]
                    index = self.model.endo_names.index(target) + 1
                    orig = [a["orig_expr"] for a in self.model.raw.get("aux_vars", []) if a["endo_index"] == index]
                    if not orig:
                        raise _Stop("index (_,0): out of bound; value 0 out of bound")
                    rhs = list(rhs or []) + [_remove_aux(self.model, orig[0])]
                RHS = RHS.replace(call, f"{target}(-1)")
        if rhs:
            e_pnames = _in_equation(self.model, "", rhs)[0]
            e_enames = variables_in_expression(self.auxlhs)
            e_xnames = variables_in_expression(rhs)
            pnames = _union(pnames, e_pnames)
            xnames = _union(xnames, set(e_xnames) - set(e_pnames))
            enames = _union(enames, e_enames)
            pairs = [(self.auxlhs, rhs)] if isinstance(rhs, str) else zip(self.auxlhs, rhs)
            for name, expression in pairs:
                out.append(f"[name='{name}']\n{name} = {expression};\n\n")
            if ispac and components is not None:
                for c in components:
                    if _text(c["coeff_str"]) != "1":
                        pnames = _union(pnames, variables_in_expression(_text(c["coeff_str"])))
        else:
            p_rhs = _in_equation(self.model, "", RHS)[0]
            x_rhs = variables_in_expression(RHS)
            xnames = _union(xnames, set(x_rhs) - set(p_rhs))
            pnames = _union(pnames, p_rhs)
        if ispac and self.growth:                                    # a list of empty strings counts as non-empty
            for g in (self.growth if isinstance(self.growth, list) else [self.growth]):
                if not g:
                    continue
                gp, ge, gx = _in_equation(self.model, "", g)
                pnames = _union(pnames, gp)
                xnames = _union(xnames, ge, gx)                      # Dynare puts the endogenous ones with the exogenous
        items = list((entry.get("tags") or {}).items())
        if not items:
            raise _Stop("index (1): out of bound; value 1 out of bound 0")
        tags = ", ".join(f"{a}='{v}'" for i, (a, v) in enumerate(items) if i == 0 or v)
        out.append(f"[{tags}]\n{lhs_expression} = {RHS};\n\n")
        self.plist = _union(self.plist, pnames)
        self.elist = _union(self.elist, enames)
        self.xlist = _union(self.xlist, xnames)

    # -- model-consistent expectations
    def z_names(self, pm, n):
        z = np.asarray(farr(pm["mce"]["z"])).ravel().astype(int)
        return [self.model.endo_names[z[c] - 1] for c in range(n)]

    def mce(self, name, pm, components):
        ctx = self.ws._pac_context()
        if components is None:
            self.auxlhs = self.z_names(pm, 1)[0]
            rhs, self.growth = _pac.write_pac_mce_expectations(ctx, name, self.auxlhs)
            return rhs
        self.auxlhs = self.z_names(pm, len(components))
        both = [_pac.write_pac_mce_expectations(ctx, name, a, c + 1) for c, a in enumerate(self.auxlhs)]
        self.growth = [g for _, g in both]
        return [r for r, _ in both]

    def mce_term(self, components):
        if components is None:
            return f"{self.auxlhs}+{self.growth}" if self.growth else self.auxlhs
        parts = []
        for c, a, g in zip(components, self.auxlhs, self.growth):
            coeff = _text(c["coeff_str"])
            if g:
                parts.append(f"{a}+{g}" if coeff == "1" else f"{coeff}*({a}+{g})")
            else:
                parts.append(a if coeff == "1" else f"{coeff}*{a}")
        return "+".join(parts)

    def target_expression(self, pm, components):
        def bare(variable, lag):
            name, transformations = _pac._aux_chain(self.ws._pac_context(), variable)
            name = f"{name}(-{lag})"
            for t in reversed(transformations):
                name = f"{t}({name})"
            return name

        endo = self.model.endo_names
        if components is None:
            i = np.asarray(farr(pm["ec"]["vars"])).ravel()[np.asarray(farr(pm["ec"]["istarget"])).ravel().astype(bool)]
            return bare(endo[int(i[0]) - 1], 1)
        parts = []
        for c in components:
            if c.get("kind") == "ll":
                continue
            variable = bare(endo[_int(c["endo_var"]) - 1], 1)
            coeff = _text(c["coeff_str"])
            parts.append(variable if coeff == "1" else f"{coeff}*{variable}")
        return "+".join(parts)

    # -- the lists of declarations
    def declarations(self, kind, names):
        partitions = self.M.get(f"{kind}_partitions")
        head = "varexo" if kind == "exo" else "var"
        if isinstance(partitions, Struct):
            vnames = list(self.model.exo_names) if kind == "exo" else \
                list(self.model.endo_names[:self.model.raw["orig_endo_nbr"]])
            for n in names:
                tags = ""
                if n in vnames:
                    i = vnames.index(n)
                    tags = ", ".join(f"{f}='{_text(partitions[f].items[i])}'" for f in partitions
                                     if _text(partitions[f].items[i]))
                    tags = f"({tags})" if tags else ""
                head += f"\n\t{n} {tags}" if tags else f"\n\t{n}"
        else:
            head += "".join(f"\n\t{n}" for n in names)
        return head + ";"


def cherrypick(ws, infile, outfold, eqtags, noresids=True, json=None, substitutetarget=False, donotpicktarget=False):
    """Write the equations ``eqtags`` of the current model (its JSON output, of ``infile.mod``) to the folder ``outfold``:
    model.inc, parameters.inc, endogenous.inc, exogenous.inc and parameter-values.inc.

    noresids: remove the exogenous variables declared ``used='estimationonly'``; json: the loaded JSON of the model;
    substitutetarget: replace ``pac_target_nonstationary`` by the expression of the target; donotpicktarget: do not write
    the equation of the target.  Returns the JSON structure.  The folder is deleted first, as in Dynare (pydyn refuses to
    delete the model's folder or one above it).  As in Dynare, an error in an equation is printed, model.inc is deleted
    and the function returns."""
    noresids = True if noresids is None else bool(noresids)
    out_path = _path(ws, outfold)
    if not outfold or _folder(ws).resolve().is_relative_to(out_path.resolve()):
        raise MatlabError(f"cherrypick: the output folder '{outfold}' is the model's folder or contains it; it would be "
                          "deleted")
    if out_path.is_dir():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    if not _path(ws, f"{infile}.mod").is_file():
        raise MatlabError(f"Cannot find {infile}.mod.")
    if not _path(ws, f"{infile}/model/json").is_dir():
        raise MatlabError(f"Cannot find {infile}/model/json folder. Did you run {infile}.mod with the json option?")
    if json is None:
        json = _json.loads((ws.model.json_dir / "modfile-original.json").read_text(encoding="utf-8"))
    run = _Cherry(ws, noresids, json, bool(substitutetarget), bool(donotpicktarget))
    out = []
    try:
        for tag in eqtags:
            run.equation(tag, out)
    except Exception as exc:                                         # Dynare's try / catch
        print(exc)
        print(f"Delete '{outfold}/model.inc' file.")
        return json
    (out_path / "model.inc").write_text("".join(out))
    if run.plist:
        (out_path / "parameters.inc").write_text("parameters " + "".join(f"{p} " for p in run.plist) + ";")
    (out_path / "endogenous.inc").write_text(run.declarations("endo", run.elist))
    if run.xlist:
        (out_path / "exogenous.inc").write_text(run.declarations("exo", run.xlist))
    if run.plist:
        values = np.asarray(farr(ws.M_["params"]), float).ravel()
        lines = []
        for p in run.plist:
            if p in ws.model.param_names:
                v = values[list(ws.model.param_names).index(p)]
                if np.isnan(v):
                    print(f"warning: Parameter {p} has no value.")
                else:
                    lines.append(f"{p} = {_num(v)};\n")
        (out_path / "parameter-values.inc").write_text("".join(lines))
    return json


# ----------------------------------------------------------------------------- aggregate.m
def textscan_number(text):
    """The number ``textscan(.., '%f')`` of Octave 8.4 reads (textscan.cc, read_double): the integer digits by
    ``r = 10 r + d``, each fraction digit added times a repeatedly multiplied 0.1, then the exponent.  It is not the
    correctly rounded value (0.7 reads as 0.7000000000000001)."""
    s = text.strip()
    sign = -1.0 if s[:1] == "-" else 1.0
    s = s[1:] if s[:1] in ("+", "-") else s
    m = re.fullmatch(r"(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?", s)
    if not m or not (m.group(1) or m.group(2)):
        return float(text)                                      # Inf, NaN
    r, step = 0.0, 1.0
    for c in m.group(1):
        r = r * 10 + int(c)
    for c in m.group(2) or "":
        step *= 0.1
        r += int(c) * step
    if m.group(3):
        e = int(m.group(3))
        r = r / 10.0 ** -e if e < 0 else r * 10.0 ** e
    return sign * r


def _read(path):
    return path.read_text(encoding="utf-8").splitlines() if path.is_file() else None


def _equation(line):
    terms = [t for t in re.split(r"[=;]", line) if t]
    first = terms[0].replace(" ", "") if terms else ""
    m = re.match(r"(diff\([-]*(log|diff)\([-+*/\w]*\)\)|(log|diff)\([(\-+*/)\w]*\)|\w*)", first)
    if not m or not m.group(0):
        raise MatlabError("Malformed equation.")
    if m.group(0) == "log":
        raise MatlabError("Malformed equation: log of log or diff are not allowed.")
    if len(terms) < 2:
        raise MatlabError("index (2): out of bound")
    return m.group(0), terms[1]


def _variable_of(lhs):
    v = [t for t in re.split(r"diff|log|\(|\)|\+|-|\*|/", lhs) if t]
    if len(v) > 1:
        raise MatlabError("Malformed equation: no more than one endogenous variable can be used on the LHS.")
    return v[0]


def _declared(folders, name, head, required):
    out = []
    for folder, shown in folders:
        lines = _read(folder / name)
        if lines is None:
            if required:
                raise MatlabError(f"aggregate: cannot open {shown}/{name}")
            continue
        for line in lines:
            if line == head:
                continue
            line = line.replace("\t", "").replace(";", "")
            m = re.search(r"(\w+)\s*(\(.*\))", line)
            if m:
                out.append((m.group(1), m.group(2)))
                continue
            m = re.search(r"\w+", line)
            if not m:
                raise MatlabError(f"aggregate: no variable name in {shown}/{name}")
            out.append((m.group(0), ""))
    first = {}
    for n, t in out:
        first.setdefault(n, t)
    return list(first.items())


def aggregate(ws, ofile, dynopt=None, rootfolder=None, *folders):
    """Put the folders written by :func:`cherrypick` together into the file ``ofile``.

    dynopt: a list of preprocessor options for the first line; rootfolder: with it, each equation gets a ``blockname``
    tag made of the folder's name below ``rootfolder/blocks``; folders: the folders to put together."""
    if dynopt and not isinstance(dynopt, (list, tuple)):
        raise MatlabError("Second argument has to be a cell array (list of options for Dynare preprocessor).")
    firstline = " ".join(["// --+ options:", *dynopt, "+--"]) if dynopt else ""
    at = [(_path(ws, f), f) for f in folders]
    replicate = Context(ws).replicate_bugs

    plist = None
    for folder, _ in at:
        lines = _read(folder / "parameters.inc")
        if lines is None:
            continue
        words = re.split(r"parameters| |;", lines[0] if lines else "")
        plist = [w for w in (words if plist is None else _union(plist, words)) if w]

    equations, tags, count = [], {}, 0
    for folder, shown in at:
        lines = _read(folder / "model.inc")
        if lines is None:
            raise MatlabError(f"aggregate: cannot open {shown}/model.inc")
        model = [x for x in lines if x]
        eqtag = False
        for j, line in enumerate(model):
            if re.search(r"\[.*\]", line):
                if eqtag:
                    raise MatlabError("An equation tag must be followed by an equation.")
                if j + 1 >= len(model):
                    raise MatlabError("index (_,_): out of bound; an equation tag without equation")
                wanted = f"name='{_variable_of(_equation(model[j + 1])[0])}'"
                right, dynare = _retag(line, wanted, True), _retag(line, wanted, False)
                if right != dynare and dynare_bug("aggregate-loses-tags", replicate, ws.model):
                    right = dynare
                line = right
                if rootfolder:
                    block = str(shown).replace(f"{rootfolder}/blocks/", "")
                    if "/" not in block:
                        raise MatlabError("index (1): out of bound; value 1 out of bound 0")
                    line = f"[blockname='{block.split('/')[0]}',{line[1:]}".rstrip()
                tags[count] = line
                eqtag = True
            else:
                lhs, rhs = _equation(line)
                equations.append((_variable_of(lhs), lhs, rhs))
                eqtag = False
                count += 1
    # eqlist(idx,:): the first equation of each endogenous variable, with its tag
    kept = {}
    for k, (name, lhs, rhs) in enumerate(equations):
        kept.setdefault(name, (lhs, rhs, tags.get(k, "")))

    elist = _declared(at, "endogenous.inc", "var", True)
    xlist = _declared(at, "exogenous.inc", "varexo", False)

    rows = []                                                 # name, value, folder
    for folder, shown in at:
        for line in _read(folder / "parameter-values.inc") or []:
            words = [w for w in re.split(r"[;= ]+", line) if w]
            if len(words) == 2:
                value = textscan_number(words[1]) if reflapack.exact() else float(words[1])
                rows.append([words[0], value, shown])
    i = 1
    while i < len(rows):
        before = [k for k in range(i) if rows[k][0].lower() == rows[i][0].lower()]
        if not before:
            i += 1
            continue
        old, new = rows[before[0]][1], rows[i][1]
        if np.isnan(old):
            del rows[before[0] if not np.isnan(new) else i]
        elif np.isnan(new):
            del rows[i]
        elif abs(old - new) > 1e-10:
            raise MatlabError(f"More than one assigment for parameter {rows[i][0]} with different values (see "
                              f"cherrypicked files in {rows[i][2]} and {rows[before[0]][2]}).")
        else:
            del rows[i]
    missing = "".join(f"Parameter {n} has no value.\n" for n, v, _ in rows if np.isnan(v))
    if missing:
        raise MatlabError(missing)
    calibration = "".join(f"{n} = {_num(v)};\n" for n, v, _ in rows)

    declared = dict(elist)
    if not set(kept) <= set(declared):
        raise MatlabError("Something is wrong with the endogenous variables.")
    endo = [(n, declared[n]) for n in sorted(kept)]
    xfirst = {}
    for n, t in xlist + [(n, t) for n, t in elist if n not in kept]:
        xfirst.setdefault(n, t)
    xlist = [(n, xfirst[n]) for n in sorted(xfirst) if n not in kept]

    def lines_of(pairs):
        return "".join(f"\t{n} {t}\n" if t else f"\t{n}\n" for n, t in pairs)

    out = [firstline + "\n\n" if firstline else "", "var\n", lines_of(endo), ";\n\n"]
    if plist:
        out.append("parameters\n" + "".join(f"\t{p}\n" for p in plist) + ";\n\n" + calibration)
    if xlist:
        out.append("\n\nvarexo\n" + lines_of(xlist) + ";\n")
    out.append("\n@#ifdef InvertModel\n    @#if InvertModel\n        @#include \"model-inversion-setup.inc\"\n"
               "    @#endif\n@#endif\n\nmodel;\n\n")
    for name, (lhs, rhs, tag) in kept.items():
        if tag:
            out.append(f"\t{tag}\n")
        out.append(f"\t{lhs} = {rhs};\n\n")
    out.append("end;")
    target = _path(ws, ofile)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(out))


# ----------------------------------------------------------------------------- MATLAB lines
def _struct(v):
    """jsondecode's values (with loadjson_.m's cell arrays at the top level)."""
    if isinstance(v, dict):
        return Struct({k: _struct(x) for k, x in v.items()})
    if isinstance(v, list):
        return Cell([_struct(x) for x in v], (len(v), 1))
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return np.float64(v)
    return v


def _plain(v):
    if isinstance(v, Struct):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, Cell):
        return [_plain(x) for x in v.items]
    return v


def _empty(a):
    return a is None or (isinstance(a, np.ndarray) and a.size == 0)


def _strings(a, what):
    if isinstance(a, Cell) and all(isinstance(x, str) for x in a.items):
        return list(a.items)
    raise MatlabError(what)


def matlab_cherrypick(ws, args, nargout):
    if not 3 <= len(args) <= 7:
        raise MatlabError("Invalid call to cherrypick" if len(args) < 3 else
                          "Invalid call to cherrypick: called with too many inputs")
    infile, outfold, eqtags, *rest = args
    rest += [None] * (4 - len(rest))
    noresids, js, substitute, donot = (None if _empty(a) else a for a in rest)

    def flag(a, default):
        return default if a is None else bool(np.asarray(farr(a)).reshape(-1)[0])

    if not isinstance(infile, str) or not isinstance(outfold, str):
        raise MatlabError("cherrypick: the first two arguments must be character arrays")
    out = cherrypick(ws, infile, outfold, _strings(eqtags, "cherrypick: the third argument must be a cell array of "
                                                            "equation tags"),
                     flag(noresids, True), None if js is None else _plain(js), flag(substitute, False), flag(donot, False))
    return [_struct(out)] if nargout else []


def matlab_aggregate(ws, args, nargout):
    if len(args) < 3:
        raise MatlabError("Invalid call to aggregate")
    ofile, dynopt, rootfolder, *folders = args
    if _empty(dynopt) or (isinstance(dynopt, Cell) and not dynopt.items) or (isinstance(dynopt, str) and not dynopt):
        dynopt = None
    elif isinstance(dynopt, Cell):
        dynopt = _strings(dynopt, "aggregate: the options must be character arrays")
    root = None if _empty(rootfolder) or (isinstance(rootfolder, str) and not rootfolder) else str(rootfolder)
    if not isinstance(ofile, str) or not all(isinstance(f, str) for f in folders):
        raise MatlabError("aggregate: the file and folder names must be character arrays")
    aggregate(ws, ofile, dynopt, root, *folders)
    return []
