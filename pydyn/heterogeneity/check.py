# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Port of matlab/+heterogeneity/check_steady_state_input.m of Dynare 7.2 (Copyright (C) 2025-2026 Dynare Team, author Normann Rion,
# GPL-3.0-or-later), modified in 2026.
"""``heterogeneity.check_steady_state_input``: is the steady state the user gives complete and consistent with the model?  The checks, their order
and their messages are Dynare's."""
from __future__ import annotations

import numpy as np

from ..dynare_bugs import dynare_bug
from ..matlab import Cell, MatlabError, SparseMatrix, Struct, _F, is_num, ret

_BAD = "Misspecified steady-state input `steady_state`"


def cellstr(names, row=False):
    names = list(names)
    return Cell(names, ((1, len(names)) if row else (len(names), 1)) if names else (0, 0))


def number(v):
    """The value as a real array with MATLAB's shape, or None where it is not a dense real numeric array (``isnumeric && isreal && ~issparse``)."""
    if isinstance(v, SparseMatrix) or not is_num(v):
        return None
    a = np.asarray(v)
    if a.dtype.kind not in "fiu":
        return None
    return a.astype(float).reshape(1, 1) if a.ndim == 0 else a.astype(float)


def _vector(a):
    return a is not None and a.ndim == 2 and 1 in a.shape


def is_struct(v):
    return isinstance(v, Struct) or hasattr(v, "field_names")


def _isfield(f, s, name=None):
    if not (isinstance(s, Struct) and f in s):
        raise MatlabError(f"{_BAD}: the `{name or f}` field is missing.")


def _isstruct(v, name):
    if not is_struct(v):
        raise MatlabError(f"{_BAD}: the `{name}` field should be a structure.")


def _fun(f, name, symbs, fun, text, eq=None):
    bad = [s for s in symbs if (not fun(f[s]) if eq is None else fun(f[s]) != eq)]
    if bad:
        raise MatlabError(f"{_BAD}: the following fields in `{name}` {text}: {' '.join(bad)}.")


def _missing(f, name, symbs, quiet, warn):
    bad = [s for s in symbs if s not in f]
    if bad:
        raise MatlabError(f"{_BAD}. The following fields are missing in `{name}`: {' '.join(bad)}.")
    _redundant(f, name, symbs, quiet, warn)


def _redundant(f, name, symbs, quiet, warn):
    more = [] if quiet else [s for s in f if s not in symbs]
    if more:
        warn(f"Steady-state input `steady_state`. The following fields are redundant in `{name}`: {' '.join(more)}.")


def _size(v, d):
    s = np.shape(number(v))
    return s[d] if d < len(s) else 1


def _permutation(s, name, symbs):
    """The entries of ``s.order``; None where the field is absent."""
    if "order" not in s:
        return None
    f = s["order"]
    if not (isinstance(f, Cell) and all(isinstance(x, str) for x in f.items)):
        raise MatlabError(f"{_BAD}: the `{name}.order` field should be a cell array of character vectors or a string array.")
    bad = sorted(set(f.items) - set(symbs))
    if bad:
        raise MatlabError(f"{_BAD}: the set of variables of the `{name}.order` field is not consistent with the information in M_ and the other "
                          f"fields in the steady-state structure `steady_state`. Problematic variables: {' '.join(bad)}.")
    return list(f.items)


def _positions(order, names):
    out = []
    for n in names:
        at = [i for i, x in enumerate(order) if x == n]
        if len(at) != 1:
            raise MatlabError("cellfun: all values must be scalars when UniformOutput = true; use the 'UniformOutput', false option")
        out.append(at[0])
    return out


def _permute(v, order):
    a = number(v)
    if a is None:
        return v
    if a.ndim > len(order):
        raise MatlabError("permute: PERM is too short")
    return ret(np.asfortranarray(np.transpose(a.reshape(a.shape + (1,) * (len(order) - a.ndim)), order)))


def _column(a):
    return ret(a.reshape(-1, 1))


def _increasing(v):
    return bool(np.all(np.diff(number(v).ravel()) > 0))


def _grids(ss, sizes, states, pol, opt, required, warn, replicate, run):
    """validate_d_grids"""
    d = ss.get("d")
    grids = d.get("grids") if isinstance(d, Struct) else None
    shared = (f"no distribution-specific grid is set for states {' '.join(states)}. The policy grids in `steady_state.pol.grids` shall be used.")

    def default():
        sizes["d"] = sizes["pol"].clone()
        dd = ss.get("d")
        ss["d"] = dd = dd.clone() if isinstance(dd, Struct) else Struct()
        dd["grids"] = ss["pol"]["grids"]
    if grids is None:
        if required and not opt["no_warning_d_grids"]:
            warn("In the steady-state input `steady_state.d.grids`, " + shared)
        return default()
    _isstruct(grids, "steady_state.d.grids")
    symbs = list(grids)
    if not symbs:
        if not opt["no_warning_redundant"]:
            warn("In the steady-state input `steady_state.d.grids`, " + shared)
        return default()
    more = [s for s in symbs if s not in states]
    if more:
        if not opt["no_warning_redundant"]:
            warn("In the steady-state input `steady_state.d.grids`, the following specification for the states grids in the distribution structure "
                 f"are not useful: {' '.join(more)}.")
        symbs = [s for s in symbs if s in states]
    name = "steady_state.d.grids"
    _fun(grids, name, symbs, lambda x: _vector(number(x)), "are not dense real vectors")
    _fun(grids, name, symbs, lambda x: not np.isnan(number(x)).any(), "contain NaN elements")
    _fun(grids, name, symbs, _increasing, "are not strictly increasing")
    for s in symbs:
        a, b = number(grids[s]).ravel(), number(pol["grids"][s]).ravel()
        for at, word in ((0, "minimum"), (-1, "maximum")):
            if a[at] != b[at]:
                raise MatlabError(f"{_BAD}: `steady_state.d.grids.{s}` has {word} value {a[at]:.6f} which differs from "
                                  f"`steady_state.pol.grids.{s}` {word} {b[at]:.6f}.")
    ss["d"] = ss["d"].clone()
    ss["d"]["grids"] = new = grids.clone()
    sizes["d"] = sd = Struct(states=Struct())
    for s in symbs:
        a = number(grids[s])
        sd["states"][s] = _F(a.size)
        if a.shape[0] == 1:
            new[s] = _column(a)
    left = sorted(set(states) - set(symbs))
    if left:
        if required and not opt["no_warning_d_grids"]:
            warn("heterogeneity.het_stoch_simul: in the steady-state structure, no distribution-specific grid set for states "
                 f"{' '.join(left)}. The policy grids specified in pol.grids shall be used.")
        for s in left:
            sd["states"][s] = sizes["pol"]["states"][s]
            row, column = pol["grids"][s], ss["pol"]["grids"][s]
            new[s] = column
            if np.shape(row) != np.shape(column) and dynare_bug("het-d-grid-row", replicate, run):
                new[s] = row


def check(H, opt, given, guess=False, warn=lambda text: None, replicate=False, run=None):
    """``[steady_state, sizes, indices] = check_steady_state_input(M_, options_het_check, steady_state, flag_initial_guess)``.  ``H``: the
    :class:`pydyn.heterogeneity.host.Context` of the model; ``opt``: the fields of ``options_.heterogeneity.check``."""
    if not is_struct(given):
        raise MatlabError(f"{_BAD}: the steady-state input `steady_state` is not a structure.")
    if not isinstance(given, Struct):
        raise MatlabError("steady_state must be one structure, not an array of structures")
    ss, sizes, quiet = given.clone(), Struct(), opt["no_warning_redundant"]
    states, shocks, order = H.states, H.shocks, H.shocks + H.states
    indices = Struct(states=cellstr(states), shocks=cellstr(shocks), order=cellstr(order))

    # aggregate variables
    if H.n_agg_orig == 0:
        ss["agg"] = Struct()
    _isfield("agg", ss, "steady_state.agg")
    agg = ss["agg"]
    _isstruct(agg, "steady_state.agg")
    names = H.agg_names[:H.n_agg_orig]
    _missing(agg, "steady_state.agg", names, quiet, warn)
    sizes["agg"] = _F(len(agg))
    _fun(agg, "steady_state.agg", names, lambda x: is_num(x) and np.size(x) == 1 and not np.iscomplexobj(x), "are not real scalars")
    _fun(agg, "steady_state.agg", names, lambda x: not np.isnan(float(np.asarray(x).ravel()[0])), "contain NaN values")

    # individual shocks
    _isfield("shocks", ss, "steady_state.shocks")
    sh = ss["shocks"]
    _isstruct(sh, "steady_state.shocks")
    _isfield("Pi", sh)
    _isstruct(sh["Pi"], "steady_state.shocks.Pi")
    _isfield("grids", sh)
    _isstruct(sh["grids"], "steady_state.shocks.grids")
    ss["shocks"] = sh = sh.clone()
    sh["grids"] = sh["grids"].clone()
    for s in shocks:
        if s not in sh["grids"] or s not in sh["Pi"]:
            raise MatlabError(f"{_BAD}: shock {s} requires both `steady_state.shocks.grids.{s}` and `steady_state.shocks.Pi.{s}` to be provided.")
        g = number(sh["grids"][s])
        if not _vector(g):
            raise MatlabError(f"{_BAD}: `steady_state.shocks.grids.{s}` is not a dense real vector.")
        sh["grids"][s] = _column(g)
        _fun(sh["grids"], "steady_state.shocks.grids", [s], lambda x: not np.isnan(number(x)).any(), "contain NaN elements")
        _fun(sh["grids"], "steady_state.shocks.grids", [s], _increasing, "are not strictly increasing")
        P = number(sh["Pi"][s])
        if P is None or P.ndim != 2:
            raise MatlabError(f"{_BAD}: `steady_state.shocks.Pi.{s}` is not a dense real matrix.")
        for d, word in ((0, "row"), (1, "column")):
            if P.shape[d] != g.size:
                raise MatlabError(f"{_BAD}: `steady_state.shocks.Pi.{s}` {word} count does not match `steady_state.shocks.grids.{s}` size.")
        if np.isnan(P).any():
            raise MatlabError(f"{_BAD}: `steady_state.shocks.Pi.{s}` contains NaN elements.")
        if (P < 0).any():
            raise MatlabError(f"{_BAD}: `steady_state.shocks.Pi.{s}` contains negative elements.")
        if (np.abs(np.cumsum(P, axis=1)[:, -1] - 1) > opt["tol_check_sum"]).any():
            raise MatlabError(f"{_BAD}: `steady_state.shocks.Pi.{s}` has row sums different from 1.")
    _redundant(sh["grids"], "steady_state.shocks.grids", shocks, quiet, warn)
    _redundant(sh["Pi"], "steady_state.shocks.Pi", shocks, quiet, warn)
    sizes["n_e"], sizes["N_e"] = _F(len(shocks)), _F(1)
    for s in shocks:
        n = np.size(sh["grids"][s])
        sizes.setdefault("shocks", Struct())[s] = _F(n)
        sizes["N_e"] = _F(n * sizes["N_e"])

    # policies
    _isfield("pol", ss, "steady_state.pol")
    pol = ss["pol"]
    _isstruct(pol, "steady_state.pol")
    _isfield("values", pol, "steady_state.pol.values")
    val = pol["values"]
    _isstruct(val, "steady_state.pol.values")
    orig = H.names[:H.n_orig]
    name = "steady_state.pol.values"
    _missing(val, name, orig, True, warn)
    _redundant(val, name, orig, quiet, warn)
    _fun(val, name, orig, lambda x: number(x) is not None, "are not dense real arrays")
    _fun(val, name, orig, lambda x: not np.isnan(number(x)).any(), "contain NaN elements")
    _isfield("grids", pol, "steady_state.pol.grids")
    grids, gname = pol["grids"], "steady_state.pol.grids"
    _isstruct(grids, gname)
    _missing(grids, gname, states, quiet, warn)
    _fun(grids, gname, states, lambda x: _vector(number(x)), "are not dense real vectors")
    _fun(grids, gname, states, lambda x: not np.isnan(number(x)).any(), "contain NaN elements")
    _fun(grids, gname, states, _increasing, "are not strictly increasing")
    sizes["n_a"] = _F(len(states))
    sizes["pol"] = sp = Struct(N_a=_F(1), states=Struct())
    for s in states:
        sp["states"][s] = _F(np.size(grids[s]))
        sp["N_a"] = _F(np.size(grids[s]) * sp["N_a"])
    sizes["N_sp"] = _F(sizes["N_e"] * sp["N_a"])
    ss["pol"] = new = pol.clone()
    new["grids"] = grids.clone()
    for s in states:
        new["grids"][s] = _column(number(grids[s]))
    sizes["n_pol"] = _F(H.nh)
    _fun(val, name, orig, lambda x: number(x).ndim, "have a number of dimensions that is not consistent with the number of states and shocks",
         len(order))
    given_order = _permutation(pol, "steady_state.pol", order)
    if given_order is None:
        raise MatlabError("invalid use of undefined value")
    perm = _positions(given_order, order)
    for group, what, size in ((shocks, "shocks", sizes.get("shocks")), (states, "pol", sp["states"])):
        for s, d in zip(group, _positions(given_order, group)):
            _fun(val, name, orig, lambda x, d=d: _size(x, d),
                 f"have a dimension-{d + 1} size that is not compatible with the size steady_state.{what}.grids.{s}.", int(size[s]))
    new["values"] = Struct((k, _permute(v, perm)) for k, v in val.items())

    # distribution
    if not guess:
        _isfield("d", ss, "steady_state.d")
        d = ss["d"]
        _isfield("hist", d, "steady_state.d.hist")
        h = number(d["hist"])
        if h is None:
            raise MatlabError(f"{_BAD}: `steady_state.d.hist` is not a dense real array.")
        if np.isnan(h).any():
            raise MatlabError(f"{_BAD}: `steady_state.d.hist` contains NaN elements.")
        _grids(ss, sizes, states, pol, opt, True, warn, replicate, run)
        ss["d"] = ss["d"].clone()
        d_order = _permutation(d, "steady_state.d", order)
        if d_order is None:
            d_order = given_order
        for group, size in ((shocks, sizes.get("shocks")), (states, sizes["d"]["states"])):
            for s, k in zip(group, _positions(d_order, group)):
                if _size(h, k) != int(size[s]):
                    raise MatlabError(f"{_BAD}: dimension {k + 1} of `steady_state.d.hist` and `steady_state."
                                      f"{'shocks' if group is shocks else 'pol'}.grids.{s}` have incompatible sizes.")
        ss["d"]["hist"] = _permute(h, _positions(d_order, order))
    else:
        _grids(ss, sizes, states, pol, opt, False, warn, replicate, run)
    sizes["d"] = sd = sizes["d"].clone()
    n = 1
    for s in states:
        n *= int(sd["states"][s])
    sd["N_a"] = _F(n)
    sizes["N_om"] = _F(n * sizes["N_e"])
    new["order"] = indices["order"]
    ss["d"] = ss["d"].clone()
    ss["d"]["order"] = indices["order"]
    return ss, sizes, indices
