# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""What the functions of ``+heterogeneity`` take from ``M_``, and the model's equations as tapes (:mod:`pydyn.heterogeneity.tape`)."""
from __future__ import annotations

import json

import numpy as np

from ..matlab import Cell, MatlabError, Struct, farr
from ..preprocessor import HET_M_FILE
from ..dynare_bugs import dynare_bug
from .tape import Builder


def names_of(v):
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v.items] if isinstance(v, Cell) else []


def vector(v):
    return np.asarray(farr(v), float).ravel(order="F") if np.size(v) else np.zeros(0)


def elements(v):
    """The elements of a struct array."""
    if isinstance(v, Struct):
        return [v]
    if hasattr(v, "elems"):
        return list(v.elems)
    return []


def files(model):
    """The generated functions of the model (pydyn.preprocessor.model_files)."""
    f = model.__dict__.get("_het_files")
    if f is None:
        try:
            f = json.loads((model.json_dir / HET_M_FILE).read_text())
        except (OSError, ValueError):
            raise MatlabError("the functions of the heterogeneous-agent model are missing: Dynare's preprocessor could not write them") from None
        model._het_files = f
    return f


class Equations:
    """The generated functions as registers of two builders: ``agg`` the aggregate block, ``het`` the agents'."""

    def __init__(self, f, na, nx, npar, nix, nh, nhx):
        self.agg = self.aux = None
        if "dynamic_resid" in f:
            b = self.agg = Builder(dict(y=3 * na, x=nx, params=npar, steady_state=na, yagg=nix))
            self.agg_resid = b.function([f["dynamic_resid_tt"], f["dynamic_resid"]], "residual")
            self.agg_g1 = b.function([f["dynamic_resid_tt"], f["dynamic_g1_tt"], f["dynamic_g1"]], "g1_v")
        if "set_auxiliary_variables" in f:
            b = self.aux = Builder(dict(y=na, x=nx, yagg=nix, params=npar))
            self.agg_aux = b.function([f["set_auxiliary_variables"]], "y")
        b = self.het = Builder(dict(y=3 * na, x=nx, params=npar, steady_state=3 * na, paramsh=npar, yh=3 * nh, xh=nhx))
        self.het_aux = []
        text = f.get("dynamic_het1_set_auxiliary_variables")
        for lv in range(16 if text else 0):
            out = b.function([text], "yh", step=lv)
            if not out:
                break
            self.het_aux.append(out)
        self.het_resid = b.function([f["dynamic_het1_resid_tt"], f["dynamic_het1_resid"]], "residual")
        self.het_g1 = b.function([f["dynamic_het1_resid_tt"], f["dynamic_het1_g1_tt"], f["dynamic_het1_g1"]], "g1_v")
        b = self.bounds = Builder(dict(params=npar))
        self.lb = b.function([f["dynamic_het1_complementarity_conditions"]], "lb")
        self.ub = b.function([f["dynamic_het1_complementarity_conditions"]], "ub")


class Context:
    def __init__(self, model, M):
        self.model = model
        het = elements(M.get("heterogeneity"))
        if len(het) != 1:
            raise MatlabError("Heterogeneous-agent models with more than one heterogeneity dimension are not allowed yet!")
        H = het[0]

        def num(s, k):
            return int(float(np.ravel(farr(s[k]))[0]))
        self.nh, self.n_orig, self.nx = num(H, "endo_nbr"), num(H, "orig_endo_nbr"), num(H, "exo_nbr")
        self.names, self.shocks = names_of(H["endo_names"]), names_of(H["exo_names"])
        self.state_var = vector(H["state_var"]).astype(int) - 1
        self.states = [self.names[i] for i in self.state_var]
        self.n_agg, self.n_agg_orig = num(M, "endo_nbr"), num(M, "orig_endo_nbr")
        self.n_exo = num(M, "exo_nbr")
        self.agg_names, self.exo_names, self.param_names = (names_of(M[k]) for k in ("endo_names", "exo_names", "param_names"))
        self.params = vector(M["params"])
        self.g1_row, self.g1_col = (vector(H["dynamic_g1_sparse_" + k]).astype(int) for k in ("rowval", "colval"))
        self.agg_row, self.agg_col = (vector(M["dynamic_g1_sparse_" + k]).astype(int) for k in ("rowval", "colval"))
        self.aux_vars = [(num(a, "type"), num(a, "endo_index")) for a in elements(M["aux_vars"])]
        ag = M.get("heterogeneity_aggregates")
        n = ag.shape[0] if isinstance(ag, Cell) and ag.items else 0
        self.aggregates = [(ag.items[i], int(ag.items[i + n]), int(ag.items[i + 2 * n])) for i in range(n)]
        self.n_Ix = n
        self.mult = [num(a, "endo_index") - 1 for a in elements(H.get("aux_vars")) if num(a, "type") == 15]
        self.eq = vector(H["dynamic_mcp_equations_reordering"]).astype(int) - 1
        lv = H.get("het_aux_levels")
        self.levels = [(vector(x).astype(int) - 1).tolist() for x in lv.items] if isinstance(lv, Cell) else []
        self.set_auxiliary = bool(H.get("set_auxiliary_variables", False))
        self.agg_auxiliary = bool(M.get("set_auxiliary_variables", False)) and self.n_agg > 0
        self.tags, self.het_tags = (self._tags(s.get("equations_tags")) for s in (M, H))
        self.lead_lag = np.atleast_2d(np.asarray(farr(M["lead_lag_incidence"]), float)) if np.size(M["lead_lag_incidence"]) else np.zeros((1, 0))
        eq = model.__dict__.get("_het_equations")
        if eq is None:
            eq = model._het_equations = Equations(files(model), self.n_agg, self.n_exo, len(self.param_names), self.n_Ix, self.nh, self.nx)
        self.equations = eq

    @staticmethod
    def _tags(t):
        """{equation number: its name tag}"""
        out = {}
        if isinstance(t, Cell) and t.items:
            n = t.shape[0]
            for i in range(n):
                if str(t.items[i + n]).startswith("name"):
                    out.setdefault(int(t.items[i]), str(t.items[i + 2 * n]))
        return out

    # ------------------------------------------------------------------ evaluation
    def _steady(self, tape, yy):
        """load_steady_state.m hands [] as ``steady_state`` to the generated functions."""
        used = sorted({i for _, r, a, b in tape.list for q in (a, b) for i in tape.b.deps[q] if isinstance(i, int)
                       and 0 <= i - tape.b.first["steady_state"] < tape.b.sizes["steady_state"]})
        if used and dynare_bug("het-steady-state-operator", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
            i = used[0] - tape.b.first["steady_state"] + 1
            raise MatlabError(f"steady_state({i}): out of bound 0 (dimensions are 0x0) (Dynare evaluates the equations of a model with heterogeneous "
                              "agents without the steady state, so STEADY_STATE() stops)")
        return np.zeros(0) if yy is None else yy

    def set_aux(self, y, x, yagg):
        """set_auxiliary_variables(y, x, yagg, params)"""
        if not self.agg_auxiliary or self.equations.aux is None:
            return y.copy()
        out = self.equations.agg_aux
        t = self.equations.aux.tape(list(out.values()))
        v = t.run(t.registers(y=y, x=x, yagg=yagg, params=self.params))
        y = y.copy()
        y[np.array(list(out), int) - 1] = v[:, 0]
        return y

    def _agg(self, out, yy, x, yagg):
        t = self.equations.agg.tape([out[i] for i in sorted(out)])
        return t.run(t.registers(y=yy, x=x, params=self.params, steady_state=self._steady(t, yy), yagg=yagg))[:, 0]

    def agg_resid(self, yy, x, yagg):
        return self._agg(self.equations.agg_resid, yy, x, yagg)

    def agg_g1(self, yy, x, yagg):
        from scipy import sparse
        v = self._agg(self.equations.agg_g1, yy, x, yagg)
        S = sparse.csc_array((v, (self.agg_row - 1, self.agg_col - 1)), shape=(self.n_agg, 3 * self.n_agg + self.n_exo))
        S.eliminate_zeros()
        S.sort_indices()
        return S

    def _het(self, outputs, yy, x, yh, xh, params=None, steady=None):
        """``params``, ``steady``: the parameters and the steady state as compute_steady_state_tensor hands them to the functions."""
        t = self.equations.het.tape(outputs)
        if steady is None and any("paramsh" in t.b.deps[r] for r in outputs):
            raise MatlabError("index (1): out of bound; value 1 out of bound 0 (Dynare 7.2 has no values for parameters declared with "
                              "parameters(heterogeneity=...))")
        r = t.registers(y=yy, x=x, params=self.params if params is None else params, steady_state=self._steady(t, yy) if steady is None else steady)
        return t.run(r, ("yh", "xh"), np.vstack([yh, xh]) if self.nx else yh)

    def het_aux(self, level, yy, x, yh, xh):
        """dynamic_het1_set_auxiliary_variables(..., level) at every point: changes ``yh``."""
        if level >= len(self.equations.het_aux):
            return
        out = self.equations.het_aux[level]
        yh[np.array(list(out), int) - 1] = self._het(list(out.values()), yy, x, yh, xh)

    def het_resid_g1(self, yy, x, yh, xh):
        """The residuals (nh x points) and the derivatives (nh x columns x points) of the agents' equations."""
        R, J = self.equations.het_resid, self.equations.het_g1
        v = self._het([R[i] for i in sorted(R)] + [J[i] for i in sorted(J)], yy, x, yh, xh)
        n = yh.shape[1]
        dF = np.zeros((self.nh, 3 * self.nh + self.nx + 3 * self.n_agg + self.n_exo, n), order="F")
        for k in range(len(J)):
            dF[self.g1_row[k] - 1, self.g1_col[k] - 1, :] = v[self.nh + k] + 0.0
        return np.asfortranarray(v[:self.nh]), dF

    def complementarity(self):
        """The bounds of ⟂ on the agents' variables."""
        e = self.equations
        out = []
        for d, v0 in ((e.lb, -np.inf), (e.ub, np.inf)):
            v = np.full(self.nh, v0)
            if d:
                t = e.bounds.tape(list(d.values()))
                v[np.array(list(d), int) - 1] = t.run(t.registers(params=self.params))[:, 0]
            out.append(v)
        return out
