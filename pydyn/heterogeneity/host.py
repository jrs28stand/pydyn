# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The commands and the functions ``heterogeneity.*`` as a .mod file, its MATLAB lines or Python call them: values of the interpreter in and out."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .. import matlab as _ml
from ..matlab import Cell, MatlabError, Struct, _F, farr, ret, truth
from . import kernels as K
from . import simulate as sim
from .check import check, number
from .context import Context, names_of, vector
from .bugs import as_dynare
from .load import load, model_indices
from .solve import solve
from .steady import compute


def printer(ws):
    return sys.stdout.write


def warner(ws):
    I = ws.I

    def warn(text):
        if I.warn_all:
            sys.stdout.flush()
            _ml._emit("warning: " + text + "\n", 2)
    return warn


def plain(s):
    """``options_.heterogeneity`` as nested dicts with Python numbers."""
    out = {}
    for k, v in s.items():
        if isinstance(v, Struct):
            out[k] = plain(v)
        elif isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        elif _ml.is_num(v) and np.size(v) == 1:
            out[k] = float(np.ravel(farr(v))[0])
        else:
            out[k] = v
    return out


def _fields(opt, *paths):
    for p in paths:
        d = opt
        for k in p.split("."):
            if not isinstance(d, dict) or k not in d:
                raise MatlabError(f"invalid use of undefined value (options_.heterogeneity.{p})")
            d = d[k]


def read_file(ws, opt, command):
    """The steady state that ``steady_state_file_name`` and ``steady_state_variable_name`` name: a MAT-file or a variable of the workspace."""
    name, var = opt.get("steady_state_file_name", ""), opt.get("steady_state_variable_name", "")
    if not isinstance(var, str):
        raise MatlabError("options_.heterogeneity.steady_state_variable_name must be a character array")
    if not (isinstance(name, str) and name):
        if var not in ws.vars:
            raise MatlabError(f"{command}: variable '{var}' not found in workspace. Provide either 'filename' or 'variable' option.")
        return ws.vars[var]
    base = ws.model.json_dir.parents[2]
    if not Path(name).suffix:
        if not (base / (name + ".mat")).is_file():
            raise MatlabError(f"{command}: Cannot find file: {name}.mat")
        name += ".mat"
    if not (base / name).is_file():
        raise MatlabError(f"{command}: File not found: {name}")
    from scipy.io import loadmat
    from ..results import mat_value
    try:
        data = loadmat(str(base / name), squeeze_me=False, chars_as_strings=True, struct_as_record=True, variable_names=[var])
    except NotImplementedError:                                                  # a MAT-file of version 7.3
        from ..mat73 import read_mat73
        try:
            data = read_mat73(base / name)
        except Exception as exc:  # noqa: BLE001
            raise MatlabError(f"{command}: cannot read {name} ({exc}); save it with save('-v7', ...)") from None
    except Exception as exc:  # noqa: BLE001
        raise MatlabError(f"{command}: cannot read {name}: {exc}") from None
    if var not in data:
        raise MatlabError(f"{command}: Variable '{var}' not found in file '{name}'.")
    return mat_value(data[var])


def arrays(H, het):
    """The plain arrays of ``oo_.heterogeneity`` that :func:`pydyn.heterogeneity.solve.solve` works on."""
    mat, sizes = het.get("mat"), het.get("sizes")
    if not isinstance(mat, Struct) or not isinstance(mat.get("d"), Struct) or "dF" not in mat or "dG" not in mat:
        raise MatlabError("invalid use of undefined value")
    ns = len(H.states)
    pol, d = mat["pol"], mat["d"]
    Nsp, Nom, Ne = (int(sizes[k]) for k in ("N_sp", "N_om", "N_e"))

    def two(v, n, t=float, less=0):
        return np.asfortranarray((number(v) - less).reshape(n, ns, order="F").astype(t))

    def csc(v):
        S = v.value
        S.sort_indices()
        return S.indptr.astype(np.int64), S.indices.astype(np.int32), S.data

    def grids(c):
        return [vector(g) for g in c.items]
    pg, dg = grids(pol["grids_array"]), grids(d["grids_array"])
    dF = number(mat["dF"])
    return Struct(x_bar=np.asfortranarray(number(pol["x_bar"]).reshape(H.nh, Nsp, order="F")), pol_ind=two(pol["ind"], Nsp, np.int32, 1),
                  pol_w=two(pol["w"], Nsp), pol_inv_h=two(pol["inv_h"], Nsp), pol_dims=vector(pol["dims"]).astype(int),
                  d_dims=vector(d["dims"]).astype(int), Mu=np.asfortranarray(number(mat["Mu"]).reshape(Ne, Ne, order="F")),
                  Phi_e=csc(pol["Phi_e"]), Phi=csc(d["Phi"]), same_grid=all(np.array_equal(a, b) for a, b in zip(pg, dg)), hist=vector(d["hist"]),
                  d_ind=two(d["ind"], Nom, np.int32, 1), d_w=two(d["w"], Nom), d_inv_h=two(d["inv_h"], Nom),
                  d_x_bar=number(d["x_bar"]).reshape(H.nh, Nom, order="F"), dF=dF.reshape(dF.shape + (1,) * (3 - dF.ndim)), dG=mat["dG"].value, Ne=Ne,
                  Nsp=Nsp, Nom=Nom)


_CHECK = ("check.tolf", "check.tol_check_sum", "check.no_warning_redundant", "check.no_warning_d_grids")


def do_load(ws, M, options_het, given=None, guess=False):
    H, opt = Context(ws.model, M), plain(options_het)
    _fields(opt, *_CHECK)
    if given is None:
        given = read_file(ws, opt, "heterogeneity_load_steady_state")
    return load(H, opt, given, guess, warner(ws), None if guess else printer(ws))[0]


def do_compute(ws, M, options_het, given=None):
    H, opt = Context(ws.model, M), plain(options_het)
    _fields(opt, *_CHECK, "calibration.tolf", "calibration.max_iter", "calibration.verbosity", "calibration.target_equations", "forward.max_iter",
            "forward.tol", "forward.check_every", "forward.verbosity",
            *["time_iteration." + k for k in ("max_iter", "tol", "learning_rate", "early_stopping", "verbosity", "solver_tolf", "solver_tolx",
                                              "solver_factor", "solver_max_iter", "solver_stop_on_error")])
    if given is None:
        given = read_file(ws, opt, "heterogeneity_compute_steady_state")
    fields, _, params = compute(H, opt, given, warner(ws), printer(ws))
    return fields, ret(params.reshape(-1, 1).copy()) if len(params) else np.zeros((0, 1))


def do_solve(ws, M, options_solve, het):
    H = Context(ws.model, M)
    if "indices" not in het:
        raise MatlabError("invalid use of undefined value")
    return solve(H, plain(options_solve), het, arrays(H, het))


# ---------------------------------------------------------------------------------------------- functions of MATLAB lines
def _structs(name, args, n, more=0):
    if not n <= len(args) <= n + more or not all(isinstance(a, Struct) for a in args[:n]):
        raise MatlabError(f"Invalid call to heterogeneity.{name}")


def f_load(ws, args, nargout):
    _structs("load_steady_state", args, 2, 3)
    guess = len(args) > 4 and bool(truth(args[4]))
    out = args[2].clone() if len(args) > 2 and isinstance(args[2], Struct) else Struct()
    out.update(do_load(ws, args[0], args[1], args[3] if len(args) > 3 else None, guess))
    return [out]


def f_compute(ws, args, nargout):
    _structs("compute_steady_state", args, 2, 2)
    out = args[2].clone() if len(args) > 2 and isinstance(args[2], Struct) else Struct()
    fields, params = do_compute(ws, args[0], args[1], args[3] if len(args) > 3 else None)
    out.update(fields)
    return [out, params][:max(nargout, 1)]


def f_solve(ws, args, nargout):
    if len(args) == 4:
        raise MatlabError("heterogeneity.solve with impulse responses of your own (an argument Dynare has for its tests) is not supported")
    _structs("solve", args, 3)
    return [do_solve(ws, *args)]


def f_check(ws, args, nargout):
    _structs("check_steady_state_input", args, 2, 2)
    opt = plain(args[1])
    H = Context(ws.model, args[0])
    out = check(H, opt, args[2] if len(args) > 2 else None, len(args) > 3 and bool(truth(args[3])), warner(ws),
                as_dynare("het_d_grid_row", ws.model))
    return list(out)[:max(nargout, 1)]


def f_simulate(ws, args, nargout):
    _structs("simulate", args, 3, 1)
    with ws._with_structs(M_=args[0], options_=args[1], oo_=args[2]):
        sim.simulate(ws, names_of(args[3]) if len(args) > 3 else [])
        return [ws.oo_, ws.options_][:max(nargout, 1)]


def _part(name, run):
    def f(ws, args, nargout):
        _structs(name, args[:3], 3)
        if len(args) != 5:
            raise MatlabError(f"Invalid call to heterogeneity.{name}")
        with ws._with_structs(M_=args[0], options_=args[1], oo_=args[2]):
            r = run(ws, names_of(args[3]), names_of(args[4]))
            return [ws.oo_ if r is None else r]
    return f


def f_plot_irfs(ws, args, nargout):
    _structs("plot_irfs", args[:3], 3)
    with ws._with_structs(M_=args[0], options_=args[1]):
        sim.plot_irfs(ws, args[2], names_of(args[3]), names_of(args[4]))
    return []


def f_plot_simulation(ws, args, nargout):
    _structs("plot_simulation", args[:2], 2)
    c = args[4]
    with ws._with_structs(M_=args[0], options_=args[1]):
        if np.size(args[2]) and names_of(args[3]):
            sim.plot_simulation(ws, number(args[2]), names_of(args[3]), c["figure_title"], c["filename_suffix"], c["tex_caption"], c["tex_label"])
    return []


def f_rouwenhorst(ws, args, nargout):
    if len(args) != 5 or nargout != 3:
        raise MatlabError("Rouwenhorst routine: incorrect number of inputs and/or outputs")
    for a, what in zip(args, ("1st argument (rho) must be a double", "2nd argument (sigma) must be a double", "3rd argument (N) must be an integer",
                              "4th argument (tol) must be a double", "5th argument (maxiter) must be an integer")):
        if not _ml.is_num(a) or np.size(a) != 1:
            raise MatlabError(what + " scalar")
    y, p, P = K.rouwenhorst(*[float(np.ravel(farr(a))[0]) for a in args])
    return [ret(y.reshape(-1, 1)), ret(p.reshape(-1, 1)), ret(np.asfortranarray(P))]


def f_bracket(ws, args, nargout):
    if len(args) != 2 or nargout != 2:
        raise MatlabError("Rouwenhorst routine: incorrect number of inputs and/or outputs")
    for a, what in zip(args, ("1st argument (x)", "2nd argument (xq)")):
        v = number(a)
        if v is None or v.ndim != 2 or 1 not in v.shape:
            raise MatlabError(f"{what} should be a real dense vector")
    ind, w = K.bracket(number(args[0]), number(args[1]))
    return [ret((ind + 1.0).reshape(-1, 1)), ret(w.reshape(-1, 1))]


FUNCTIONS = {"heterogeneity.load_steady_state": f_load, "heterogeneity.compute_steady_state": f_compute, "heterogeneity.solve": f_solve,
             "heterogeneity.check_steady_state_input": f_check, "heterogeneity.simulate": f_simulate,
             "heterogeneity.simulate_irfs": _part("simulate_irfs", sim.irfs),
             "heterogeneity.simulate_stochastic_shocks": _part("simulate_stochastic_shocks", sim.stochastic),
             "heterogeneity.simulate_news_shocks": _part("simulate_news_shocks", sim.news_shocks),
             "heterogeneity.plot_irfs": f_plot_irfs, "heterogeneity.plot_simulation": f_plot_simulation,
             "rouwenhorst": f_rouwenhorst, "find_bracket_linear_weight": f_bracket}


def declare(ws):
    """``M_.heterogeneity``, ``M_.heterogeneity_aggregates`` and the tags of the equations as Dynare's driver writes them."""
    from .context import files
    f = files(ws.model)
    text = f["driver"].replace("int32(", "(")
    body, _ = _ml.parse(text.split("\n"))
    ws.I.exec_block(body, ws.I.base)
    H = ws.M_["heterogeneity"].clone()
    n = int(H["exo_nbr"])
    H["Sigma_e"] = ret(np.zeros((n, n)))
    H["set_auxiliary_variables"] = np.bool_("dynamic_het1_set_auxiliary_variables" in f)
    ws.set_M("heterogeneity", H)
    ws.set_M("set_auxiliary_variables", np.bool_("set_auxiliary_variables" in f))


def shocks_block(ws, st):
    """``shocks(heterogeneity=...)``: the variances of the individual shocks, which no command of Dynare 7.2 reads."""
    m, H = ws.model, ws.M_["heterogeneity"]
    names = names_of(H["exo_names"])
    S = np.array(farr(H["Sigma_e"]), float).reshape(len(names), len(names))
    if st.get("overwrite"):
        S[:] = 0
    for d in st.get("variance", []):
        i = names.index(d["name"])
        S[i, i] = m._value(d["variance"])
    for d in st.get("stderr", []):
        i = names.index(d["name"])
        S[i, i] = m._value(d["stderr"]) ** 2
    for key in ("covariance", "correlation"):
        for d in st.get(key, []):
            i, j = names.index(d["name"]), names.index(d["name2"])
            v = m._value(d[key])
            S[i, j] = S[j, i] = v * np.sqrt(S[i, i] * S[j, j]) if key == "correlation" else v
    H = H.clone()
    H["Sigma_e"] = ret(S)
    ws.set_M("heterogeneity", H)
