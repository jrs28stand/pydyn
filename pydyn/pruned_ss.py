# This file is part of pydyn.
#
# It follows matlab/+pruned_SS/pruned_state_space_system.m of Dynare 7.2 (Copyright (C) 2020-2025 Dynare Team,
# GPL-3.0-or-later; Willi Mutschler) and mex/sources/local_state_space_iterations/local_state_space_iteration_{2,3} of
# Dynare 7.2, modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``pruned_SS.pruned_state_space_system`` and the mex-files ``local_state_space_iteration_2`` / ``_3`` for the MATLAB
interpreter of :func:`pydyn.dynare`.

The pruned state space ``z = c + A z(-1) + B inov``, ``y = ys + d + C z(-1) + D inov`` and the moments of ``y`` come from
:func:`pydyn.moments._pruned_order2` / ``_pruned_order3`` (orders 2 and 3, literal ports of the .m file) and the
first-order system below.  Parameter derivatives (``compute_derivs``) are not implemented and refused."""
from __future__ import annotations

import numpy as np

from .matlab import Struct, Unsupported, MatlabError, farr, _F


def _R():
    from . import results
    return results


def _num(x):
    return float(np.asarray(farr(x), float).ravel()[0])


#: the fields the MEX file reads of its struct arguments (position: names); the others (most of M_, options_ and dr) are not converted
_MEX_READS = {"local_state_space_iteration_k": {2: ("order_var", "ys", "restrict_var_list"),
                                                3: ("nstatic", "npred", "nboth", "nfwrd", "exo_nbr"), 4: ("order", "threads")}}


class PrunedStateSpaceMixin:
    def _functions_pruned(self):
        return {"pruned_SS.pruned_state_space_system": self.fn_pruned_state_space_system,
                "local_state_space_iteration_2": self.fn_local_state_space_iteration_2,
                "local_state_space_iteration_3": self.fn_local_state_space_iteration_3,
                "local_state_space_iteration_k": self.fn_local_state_space_iteration_k,
                "folded_to_unfolded_dr": self.fn_folded_to_unfolded_dr}

    # --------------------------------------------------------------------- pruned_state_space_system
    def fn_pruned_state_space_system(self, args, nargout):
        from . import moments as MO
        R = _R()
        if len(args) != 7:
            raise MatlabError("Invalid call to pruned_state_space_system")
        M_, opt, dr, indy, nlags, useautocorr, derivs = args
        if not all(isinstance(a, Struct) for a in (M_, opt, dr)):
            raise MatlabError("pruned_state_space_system: M_, options_ and dr must be structs")
        if bool(_num(derivs)):
            raise Unsupported("pruned_state_space_system with compute_derivs (the parameter Jacobians of the pruned state "
                              "space)", "function")
        nlags = int(round(_num(nlags))) if np.size(farr(nlags)) else 0
        useautocorr = bool(_num(useautocorr))
        order = int(round(_num(opt["order"])))
        if order < 1:
            raise MatlabError("pruned_state_space_system: options_.order must be at least 1")
        # above order 3 the .m file runs its order-3 branches (`if order > 2`) on ghx ... ghuss: the order-3 pruned state space
        order = min(order, 3)
        d = {}
        for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss", "ys"):
            if k in dr and np.size(farr(dr[k])) > 0:
                d[k] = np.asarray(farr(dr[k]), float)
        nend = int(round(_num(M_["endo_nbr"])))
        for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss"):
            if k in d and d[k].ndim == 2 and d[k].shape[0] != nend:
                d[k] = d[k].reshape(nend, -1, order="F")
        if "ghs2" in d:
            d["ghs2"] = d["ghs2"].ravel(order="F")
        d["ys"] = d["ys"].ravel(order="F")
        d["order_var"] = np.asarray(farr(dr["order_var"]), float).ravel().astype(int) - 1
        d["state_var"] = np.asarray(farr(dr["state_var"]), float).ravel().astype(int) - 1 if "state_var" in dr else \
            d["order_var"][int(_num(M_["nstatic"])):int(_num(M_["nstatic"])) + int(_num(M_["nspred"]))]
        rules = MO._Rules(self.model, d)
        if order >= 2 and not rules.has2:
            raise MatlabError("pruned_state_space_system: the second-order decision rules are missing")
        ind = np.asarray(farr(indy), float).ravel() if np.size(farr(indy)) else np.arange(1, nend + 1, dtype=float)
        indy0 = ind.astype(int) - 1
        qz = opt.get("qz_criterium", None)
        qz = 1 + 1e-6 if qz is None or np.size(farr(qz)) == 0 else _num(qz)
        o = {"qz_criterium": qz, "lyapunov_complex_threshold": _num(opt.get("lyapunov_complex_threshold", 1e-15)),
             "lyapunov_doubling_tol": _num(opt.get("lyapunov_doubling_tol", 1e-16)),
             "schur_vec_tol": _num(opt.get("schur_vec_tol", 1e-11)), "ar": nlags}
        Sigma = np.asarray(farr(M_["Sigma_e"]), float)
        ivar = rules.order_var[indy0]
        ny = len(indy0)
        out = {}
        if order == 1:
            res = self._pruned_first_order(rules, Sigma, indy0, o, nlags, useautocorr)
        else:
            if order == 3:
                MO._pruned_order3(rules, Sigma, ivar, o, out)
            else:
                MO._pruned_order2(rules, Sigma, ivar, o, out, system=True)
            Var_yi = np.full((ny, ny, nlags), np.nan)
            for i, v in enumerate(out["Var_yi"]):
                Var_yi[:, :, i] = v
            res = dict(out)
            res["Var_yi"] = Var_yi
            if useautocorr:
                Corr_yi = np.full((ny, ny, nlags), np.nan)
                sd = np.sqrt(np.diag(out["Var_y"]))
                with np.errstate(all="ignore"):
                    for i in range(nlags):
                        Corr_yi[:, :, i] = Var_yi[:, :, i] / np.outer(sd, sd)
                res["Corr_yi"] = Corr_yi
            else:
                res.pop("Corr_y", None)
        indx = np.concatenate([int(_num(M_["nstatic"])) + np.arange(1, int(_num(M_["nspred"])) + 1),
                               nend + np.arange(1, rules.ghx.shape[1] - int(_num(M_["nspred"])) + 1)]).astype(float)
        s = Struct()
        s["indx"] = R.col(indx)
        s["indy"] = R.col(ind)
        for k in ("A", "B", "C", "D"):
            s[k] = R.mat(res[k])
        s["c"] = R.col(res["c"])
        s["d"] = R.col(res["d"])
        s["Varinov"] = R.mat(res["Varinov"])
        s["Var_y"] = R.mat(res["Var_y"])
        s["Var_yi"] = res["Var_yi"] if nlags != 1 else R.mat(res["Var_yi"][:, :, 0])
        if useautocorr:
            s["Corr_y"] = R.mat(res["Corr_y"])
            s["Corr_yi"] = res["Corr_yi"] if nlags != 1 else R.mat(res["Corr_yi"][:, :, 0])
        s["E_y"] = R.col(res["E_y"])
        return [s]

    @staticmethod
    def _pruned_first_order(R, Sigma, indy, o, nlags, useautocorr):
        from . import moments as MO
        indx = R.index_states
        hx, gx = R.ghx[indx], R.ghx[indy]
        hu, gu = R.ghu[indx], R.ghu[indy]
        ny, x = len(indy), R.nspred
        A, B, c, C, D, d = hx, hu, np.zeros(x), gx, gu, np.zeros(ny)
        Var_z, Schur_u = MO.lyapunov_symm(A, B @ Sigma @ B.T, o["qz_criterium"], o["lyapunov_complex_threshold"])
        st = np.arange(ny)
        if Schur_u.shape[1] > 0:
            st = np.flatnonzero(np.all(np.abs(gx @ Schur_u) < o["schur_vec_tol"], axis=1))
        Var_y = np.full((ny, ny), np.nan)
        Cs, Ds = C[st], D[st]
        Var_y[np.ix_(st, st)] = Cs @ Var_z @ Cs.T + Ds @ Sigma @ Ds.T
        Var_y = np.where(np.abs(Var_y) < 1e-12, 0.0, Var_y)
        sdy = np.sqrt(np.diag(Var_y))[st]
        sy = np.outer(sdy, sdy)
        Var_yi = np.full((ny, ny, nlags), np.nan)
        Corr_yi = np.full((ny, ny, nlags), np.nan)
        tmp = A @ Var_z @ Cs.T + B @ Sigma @ Ds.T
        Ai = np.eye(x)
        with np.errstate(all="ignore"):
            for i in range(nlags):
                Var_yi[st[:, None], st[None, :], i] = Cs @ Ai @ tmp
                Corr_yi[st[:, None], st[None, :], i] = (Cs @ Ai @ tmp) / sy
                Ai = Ai @ A
            Corr_y = np.full((ny, ny), np.nan)
            Corr_y[np.ix_(st, st)] = Var_y[np.ix_(st, st)] / sy
        E_y = R.ys[R.order_var][indy] + 0.0
        non = np.setdiff1d(np.arange(ny), st)
        E_y[non] = np.nan
        return {"A": A, "B": B, "c": c, "C": C, "D": D, "d": d, "Varinov": Sigma.copy(), "Var_y": Var_y,
                "Var_yi": Var_yi, "Corr_y": Corr_y, "Corr_yi": Corr_yi, "E_y": E_y}

    # --------------------------------------------------------------------- the mex-files
    def fn_local_state_space_iteration_2(self, args, nargout):
        """``[y, y_] = local_state_space_iteration_2(yhat, epsilon, ghx, ghu, constant, ghxx, ghuu, ghxu[, yhat_, ss], threads)``
        (columns are particles)."""
        from .nonlinear_filters import local_state_space_iteration_2 as f
        R = _R()
        if len(args) not in (9, 11):
            raise MatlabError("local_state_space_iteration_2: must have 9 or 11 inputs")
        a = [np.asarray(farr(v), float) for v in args[:-1]]
        a = [v.reshape(-1, 1) if v.ndim < 2 else v for v in a]
        a[4] = a[4].ravel()
        if len(args) == 9:
            if nargout > 1:
                raise MatlabError("local_state_space_iteration_2: must have exactly one output argument without pruning")
            return [R.mat(f(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]))]
        if nargout > 2:
            raise MatlabError("local_state_space_iteration_2: must have exactly two output arguments with pruning")
        y, y_ = f(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9].ravel())
        return [R.mat(y), R.mat(y_)]

    def fn_local_state_space_iteration_3(self, args, nargout):
        """``[y3, ylat] = local_state_space_iteration_3(yhat, e, ghx, ghu, ghxx, ghuu, ghxu, ghs2, ghxxx, ghuuu, ghxxu, ghxuu,
        ghxss, ghuss, ss, threads, pruning)``"""
        R = _R()
        if len(args) != 17:
            raise MatlabError("local_state_space_iteration_3: must have exactly 17 inputs")
        pruning = _num(args[16]) == 1
        if pruning and nargout > 2 or (not pruning and nargout > 1):
            raise MatlabError("local_state_space_iteration_3: wrong number of output arguments")
        from . import _pfold, reflapack
        if reflapack.regroup() and nargout == (2 if pruning else 1):              # equal up to rounding (Dynare's MEX file below)
            out = _pfold.mex_3([farr(v) for v in args[:15]], pruning)
            if out is not None:
                return [R.mat(v) for v in out] if pruning else [R.mat(out)]
        out = self._mex("local_state_space_iteration_3", args, nargout)
        if out is not None:
            return out
        a = [np.asarray(farr(v), float) for v in args[:15]]
        a = [v.reshape(-1, 1) if v.ndim < 2 else v for v in a]
        yh, e, ghx, ghu, ghxx, ghuu, ghxu, ghs2, ghxxx, ghuuu, ghxxu, ghxuu, ghxss, ghuss, ss = a
        ghs2, ss = ghs2.ravel(), ss.ravel()
        m, n = ghx.shape[0], ghx.shape[1]
        s = yh.shape[1]
        if e.shape[1] != s:
            raise MatlabError("local_state_space_iteration_3: the number of columns of the shocks and the states differ")

        def kr(*vs):
            out = vs[0]
            for v in vs[1:]:
                out = (out[:, None, :] * v[None, :, :]).reshape(-1, out.shape[1])
            return out

        def sub(b):
            return yh[b * n:(b + 1) * n] if pruning else yh
        if not pruning:
            y1 = yh
            r = (ss[:, None] + 0.5 * ghs2[:, None] + ghx @ y1 + ghu @ e + 0.5 * ghxx @ kr(y1, y1) + 0.5 * ghuu @ kr(e, e)
                 + ghxu @ kr(y1, e) + (1 / 6) * ghxxx @ kr(y1, y1, y1) + (1 / 6) * ghuuu @ kr(e, e, e)
                 + 0.5 * ghxxu @ kr(y1, y1, e) + 0.5 * ghxuu @ kr(y1, e, e) + 0.5 * ghxss @ y1 + 0.5 * ghuss @ e)
            return [R.mat(r)]
        y1, y2, y3 = sub(0), sub(1), sub(2)
        l1 = ss[:, None] + ghx @ y1 + ghu @ e
        l2 = (ss[:, None] + 0.5 * ghs2[:, None] + ghx @ y2 + 0.5 * ghxx @ kr(y1, y1) + 0.5 * ghuu @ kr(e, e)
              + ghxu @ kr(y1, e))
        l3 = (ss[:, None] + ghx @ y3 + 0.5 * ghxss @ y1 + (1 / 6) * ghxxx @ kr(y1, y1, y1) + ghxu @ kr(y2, e)
              + 0.5 * ghxxu @ kr(y1, y1, e) + 0.5 * ghuss @ e + (1 / 6) * ghuuu @ kr(e, e, e) + 0.5 * ghxuu @ kr(y1, e, e)
              + 0.5 * ghxx @ (kr(y1, y2) + kr(y2, y1)))
        y3o = l1 + l2 + l3 - 2 * ss[:, None]
        return [R.mat(y3o), R.mat(np.vstack([l1, l2, l3]))]


    # --------------------------------------------------------------------- order k
    @staticmethod
    def _int_field(S, name, who):
        if not isinstance(S, Struct) or name not in S:
            raise MatlabError(f"{who}: cannot find `{name}'")
        return int(round(_num(S[name])))

    def _mex(self, name, args, nargout):
        """Dynare's Fortran MEX file ``name`` (compiled into the k-order library) on the interpreter's values, or None when the
        library does not hold it (the Python port below then runs)."""
        from . import korder
        if not korder.have_mex(name):
            return None
        reads = _MEX_READS.get(name, {})
        args = [Struct({k: a[k] for k in reads[i] if k in a}) if i in reads and isinstance(a, Struct) else a for i, a in enumerate(args)]
        try:
            conv = [korder.from_matlab(a) for a in args]
        except TypeError:
            return None
        R = _R()
        try:
            out = korder.mex_call(name, max(nargout, 1), *conv)
        except korder.MexError as exc:
            raise MatlabError(str(exc)) from None

        def back(v):
            if isinstance(v, dict):
                return Struct({k: back(x) for k, x in v.items()})
            return R.mat(v)
        return [back(v) for v in out if v is not None]

    def fn_folded_to_unfolded_dr(self, args, nargout):
        """``udr = folded_to_unfolded_dr(dr, M_, options_)`` (mex/sources/folded_to_unfolded_dr): the folded tensors ``dr.g_0`` ...
        ``dr.g_order`` of the k-order solver as unfolded ones (``g_d`` has ``nvar^d`` columns, each equal to its folded column;
        the index of the folded column is the rank of the sorted multi-index among the non-decreasing ones, in lexicographic
        order; the first index of an unfolded column is the slowest)."""
        R = _R()
        if len(args) != 3 or nargout > 1:
            raise MatlabError("folded_to_unfolded_dr: Must have exactly 3 inputs and 1 output")
        out = self._mex("folded_to_unfolded_dr", args, nargout)
        if out is not None:
            return out
        dr, M_, opt = args
        for a, nm in ((dr, "1st argument (dr)"), (M_, "2nd argument (M)"), (opt, "3rd argument (options)")):
            if not isinstance(a, Struct):
                raise MatlabError(f"folded_to_unfolded_dr: {nm} should be a struct")
        nst, npr, nbo, nfw = (self._int_field(M_, k, "folded_to_unfolded_dr") for k in ("nstatic", "npred", "nboth", "nfwrd"))
        endo_nbr = nst + npr + nbo + nfw
        nvar = npr + nbo + self._int_field(M_, "exo_nbr", "folded_to_unfolded_dr")
        order = self._int_field(opt, "order", "folded_to_unfolded_dr")
        g = []
        for d in range(order + 1):
            if f"g_{d}" not in dr or not isinstance(dr[f"g_{d}"], np.ndarray):
                raise MatlabError(f"folded_to_unfolded_dr: g_{d} is not allocated in dr")
            g.append(np.asarray(farr(dr[f"g_{d}"]), float))
        out = Struct()
        out["g_0"] = R.mat(g[0].reshape(endo_nbr, 1, order="F"))
        out["g_1"] = R.mat(g[1].reshape(endo_nbr, nvar, order="F"))
        for d in range(2, order + 1):
            out[f"g_{d}"] = R.mat(g[d].reshape(endo_nbr, -1, order="F")[:, _folded_columns(nvar, d)])
        return [out]

    def fn_local_state_space_iteration_k(self, args, nargout):
        """``ynext = local_state_space_iteration_k(yhat, epsilon, dr, M_, options_, udr)`` (mex/sources/local_state_space_iterations/
        local_state_space_iteration_k.f08): the restricted variables, in decision-rule order, of the order-k polynomial ``udr``
        (unfolded Taylor coefficients) at ``[yhat; epsilon]``, plus ``dr.ys`` reordered, by Horner's rule."""
        R = _R()
        if len(args) != 6 or nargout > 1:
            raise MatlabError("local_state_space_iteration_k: Must have exactly 5 inputs and 1 output")
        from . import reflapack
        out = self._order_k_in_blocks(*args) if reflapack.regroup() else None     # equal up to rounding (Dynare's MEX file below)
        if out is not None:
            return [R.mat(out)]
        out = self._mex("local_state_space_iteration_k", args, nargout)
        if out is not None:
            return out
        yhat, eps, dr, M_, opt, udr = args
        for a, nm in ((dr, "3rd argument (dr)"), (M_, "4th argument (M)"), (opt, "5th argument (options)"),
                      (udr, "6th argument (udr)")):
            if not isinstance(a, Struct):
                raise MatlabError(f"local_state_space_iteration_k: {nm} should be a struct")
        who = "local_state_space_iteration_k"
        nst, npr, nbo, nfw = (self._int_field(M_, k, who) for k in ("nstatic", "npred", "nboth", "nfwrd"))
        endo_nbr, nys = nst + npr + nbo + nfw, npr + nbo
        exo_nbr = self._int_field(M_, "exo_nbr", who)
        order = self._int_field(opt, "order", who)
        nvar = nys + exo_nbr
        yh = np.asarray(farr(yhat), float)
        e = np.asarray(farr(eps), float)
        if yh.ndim < 2:
            yh = yh.reshape(-1, 1)
        if e.ndim < 2:
            e = e.reshape(-1, 1)
        if e.shape[1] != yh.shape[1]:
            raise MatlabError("local_state_space_iteration_k: epsilon and yhat don't have the same number of columns")
        if yh.shape[0] != nys:
            raise MatlabError("local_state_space_iteration_k: yhat should be a double precision matrix with npred+nboth rows")
        if e.shape[0] != exo_nbr:
            raise MatlabError("local_state_space_iteration_k: epsilon should be a double precision matrix with exo_nbr rows")
        order_var = np.asarray(farr(dr["order_var"]), float).ravel().astype(int) - 1
        ys = np.asarray(farr(dr["ys"]), float).ravel()
        if order_var.size != endo_nbr or ys.size != endo_nbr:
            raise MatlabError("local_state_space_iteration_k: Fields dr.order_var and dr.ys should be real dense vectors with endo_nbr elements")
        ys_reordered = ys[order_var]
        rvl = np.asarray(farr(dr["restrict_var_list"]), float).ravel().astype(int) - 1
        threads = opt.get("threads") if isinstance(opt, Struct) else None
        if not isinstance(threads, Struct) or "local_state_space_iteration_k" not in threads:
            raise MatlabError("local_state_space_iteration_k: Cannot find `threads' in options_")
        g = []
        for d in range(order + 1):
            if f"g_{d}" not in udr:
                raise MatlabError(f"local_state_space_iteration_k: g_{d} is not allocated in dr")
            g.append(np.asarray(farr(udr[f"g_{d}"]), float))
        z = np.vstack([yh, e])                                      # nvar x nparticles
        cur = _horner(g, z, endo_nbr, nvar, order)
        out = cur[rvl, :] + ys_reordered[rvl][:, None]
        return [R.mat(out)]


    @staticmethod
    def _order_k_in_blocks(yhat, eps, dr, M_, opt, udr):
        """``local_state_space_iteration_k`` by :mod:`pydyn._pfold`, or None (anything unusual is left to the MEX file and its messages)."""
        from . import _pfold
        try:
            order = int(round(_num(opt["order"])))
            opt["threads"]["local_state_space_iteration_k"]
            X, E, ys = (np.asarray(farr(v), float) for v in (yhat, eps, dr["ys"]))
            ov, rows = (np.asarray(farr(dr[k]), float).ravel().astype(int) - 1 for k in ("order_var", "restrict_var_list"))
            sizes = {k: int(round(_num(M_[k]))) for k in ("nstatic", "npred", "nboth", "nfwrd", "exo_nbr")}
            g = [np.asarray(farr(udr[f"g_{d}"]), float) for d in range(order + 1)]
        except (KeyError, TypeError, ValueError, AttributeError, IndexError, MatlabError):
            return None
        n = sizes["nstatic"] + sizes["npred"] + sizes["nboth"] + sizes["nfwrd"]
        if order < 1 or X.ndim != 2 or E.ndim != 2 or any(G.ndim != 2 for G in g) or ov.size != n or ys.size != n or not rows.size \
                or X.shape[0] != sizes["npred"] + sizes["nboth"] or E.shape[0] != sizes["exo_nbr"] or rows.min() < 0 or rows.max() >= n:
            return None
        return _pfold.mex_k(X, E, g, ys.ravel()[ov], rows)


def _folded_columns(n, d):
    """For each of the ``n**d`` unfolded columns (first index slowest) the 0-based column of the folded tensor: the rank of the
    sorted index among the non-decreasing ``d``-tuples of ``1..n`` in lexicographic order."""
    from itertools import combinations_with_replacement
    rank = {t: k for k, t in enumerate(combinations_with_replacement(range(n), d))}
    idx = np.indices((n,) * d).reshape(d, -1).T                     # row-major: first index slowest
    return np.array([rank[tuple(sorted(r))] for r in idx.tolist()], dtype=int)


def _horner(g, z, ny, nvar, order):
    """libkordersim's ``eval`` for every column of ``z``: Horner evaluation of the polynomial with the unfolded coefficients
    ``g[0..order]`` (``g[d]`` has ``nvar**d`` columns, first index slowest); returns ``ny x nparticles``."""
    n = z.shape[1]
    if order == 1:
        h1 = np.repeat(g[1][:, :, None], n, axis=2)                 # ny x nvar x n
    else:
        h = np.einsum("ikj,jn->ikn", g[order].reshape(ny, nvar ** (order - 1), nvar), z)      # contract the last index
        for d in range(order - 1, 1, -1):
            h = h + g[d][:, :, None]
            h = np.einsum("ikjn,jn->ikn", h.reshape(ny, nvar ** (d - 1), nvar, n), z)
        h1 = h + g[1][:, :, None]
    return np.einsum("ijn,jn->in", h1, z) + g[0].reshape(ny, 1)
