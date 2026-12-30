# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Behaviour follows Dynare 7.2 (matlab/accessors/*_shock_skew*.m, matlab/distributions/closed_skew_normal/*.m; Copyright (C)
# Dynare Team, GPL-3.0-or-later).
"""Skewed shocks in the results layer: ``M_.Skew_e``, ``M_.csn``, ``set_shock_skew_value``, ``get_shock_skew_by_name`` and Dynare's
functions of the closed skew normal distribution for MATLAB lines (numbers: :mod:`pydyn.skew_normal`)."""
from __future__ import annotations

import numpy as np

from . import skew_normal as _sn
from .matlab import MatlabError, Struct, Unsupported, farr, _F


def _R():
    from . import results
    return results


def _num(x):
    return np.asarray(farr(x), float)


def _col(x):
    return np.asarray(farr(x), float).ravel(order="F")


def _mat(x):
    """A matrix value of the interpreter."""
    x = np.asarray(x, float)
    return _F(x.item()) if x.shape == (1, 1) else np.array(x, order="F")


class SkewMixin:
    @property
    def _replicate(self):
        return bool(getattr(self.model, "_replicate_dynare_bugs", False))

    def _functions_skew(self):
        def guard(f):
            def run(args, nargout):
                try:
                    return f(args, nargout)
                except _sn.CSNError as exc:
                    raise MatlabError(str(exc)) from None
            return run
        return {"get_shock_skew_by_name": self.fn_get_shock_skew_by_name, "set_shock_skew_value": self.fn_set_shock_skew_value,
                **{k: guard(f) for k, f in {
                    "csn_update_specification": self.fn_csn_update_specification, "csn_mean": self.fn_csn_mean,
                    "csn_variance": self.fn_csn_variance, "csn_quantile": self.fn_csn_quantile,
                    "csn_prune_distribution": self.fn_csn_prune_distribution, "rand_multivariate_csn": self.fn_rand_multivariate_csn,
                    "csn_statespace_linear_transform": self.fn_csn_statespace_linear_transform,
                    "gaussian_log_mvncdf_mendell_elston": self.fn_mendell_elston}.items()}}

    # ------------------------------------------------------------------ M_.csn
    @staticmethod
    def csn_struct(csn, tag="M_.csn"):
        R = _R()
        return R.rstruct(tag, mu_e=R.col(csn.mu), Sigma_e=_mat(csn.Sigma), Gamma_e=_mat(csn.Gamma), nu_e=R.col(csn.nu),
                         Delta_e=_mat(csn.Delta))

    def pull_csn(self):
        """``M_.csn`` as it stands (None without the field)."""
        s = self.M_.get("csn")
        if not isinstance(s, Struct):
            return None
        n = self.model.n_exo
        return _sn.CSN(_col(s["mu_e"]), _num(s["Sigma_e"]).reshape(n, n), _num(s["Gamma_e"]).reshape(n, n), _col(s["nu_e"]),
                       _num(s["Delta_e"]).reshape(n, n))

    def update_csn(self, who, Sigma=None, Skew=None):
        """``M_.csn = csn_update_specification(M_.Sigma_e, M_.Skew_e)``."""
        m = self.model
        try:
            csn = _sn.update_specification(m.Sigma_e if Sigma is None else Sigma, m.Skew_e if Skew is None else Skew)
        except _sn.CSNError as exc:
            raise _R().ResultsError(f"{who}: {exc}", matlab_message=str(exc)) from None
        self.set_M("csn", self.csn_struct(csn))
        m._csn = csn
        return csn

    def _with_csn(self, M):
        """``M_.csn = csn_update_specification(M_.Sigma_e, M_.Skew_e)`` on the struct ``M`` (set_all_parameters.m, set_parameters_locally.m)."""
        try:
            csn = _sn.update_specification(np.atleast_2d(_num(M["Sigma_e"])), _num(M["Skew_e"]))
        except _sn.CSNError as exc:
            raise MatlabError(str(exc)) from None
        return _R().struct_set(M, "csn", self.csn_struct(csn))

    # ------------------------------------------------------------------ matlab/accessors
    def fn_get_shock_skew_by_name(self, args, nargout):
        """matlab/accessors/get_shock_skew_by_name.m: ``(shock)`` or ``(shock1, shock2, shock3)``, from the sparse M_.Skew_e."""
        if len(args) not in (1, 3) or not all(isinstance(a, str) for a in args):
            raise MatlabError("get_shock_skew_by_name must be called with (exoname) or (exoname1, exoname2, exoname3)")
        idx = sorted(self._shock_index(a) + 1 for a in (args if len(args) == 3 else args * 3))
        table = _num(self.M_["Skew_e"]).reshape(-1, 4)
        hit = table[np.all(table[:, :3] == idx, axis=1), 3]
        return [_F(hit[0]) if hit.size else _F(0.0)]

    def fn_set_shock_skew_value(self, args, nargout):
        """matlab/accessors/set_shock_skew_value.m: ``(shock, value)`` or ``(shock1, shock2, shock3, value)``."""
        from .model import with_skewness
        if len(args) not in (2, 4) or not all(isinstance(a, str) for a in args[:-1]):
            raise MatlabError("set_shock_skew_value must be called with (exoname, value) or (exoname1, exoname2, exoname3, value)")
        exo = [str(x) for x in self.M_["exo_names"].items]
        for a in args[:-1]:
            if a not in exo:
                raise MatlabError(f"Shock name {a} doesn't exist")
        value = _col(args[-1])
        if value.size != 1:
            raise MatlabError("set_shock_skew_value: the value must be a scalar")
        names = args[:-1] if len(args) == 4 else args[:1] * 3
        table = with_skewness(_num(self.M_["Skew_e"]), [exo.index(a) + 1 for a in names], float(value[0]))
        self.set_M("Skew_e", table)
        self.model.Skew_e = table.copy()
        return []

    # ------------------------------------------------------------------ matlab/distributions
    def fn_csn_update_specification(self, args, nargout):
        if len(args) != 2:
            raise MatlabError("Invalid call to csn_update_specification")
        return [self.csn_struct(_sn.update_specification(np.atleast_2d(_num(args[0])), _num(args[1])), "csn")]

    @staticmethod
    def _csn_args(args, who, lead=0, tail=0, mu=True):
        n = lead + 4 + mu
        if not n <= len(args) <= n + tail:
            raise MatlabError(f"Invalid call to {who}")
        a = list(args[lead:n])
        out = [_col(a.pop(0))] if mu else []
        S, G, nu, D = a
        S, D = np.atleast_2d(_num(S)), np.atleast_2d(_num(D))
        nu = _col(nu)
        out += [S, _num(G).reshape(len(nu), S.shape[0], order="F"), nu, D if D.size else np.zeros((0, 0))]
        return out, list(args[:lead]), list(args[n:])

    def fn_csn_mean(self, args, nargout):
        a, _, (f,) = self._csn_args(args, "csn_mean", tail=1)
        return [_R().col(_sn.mean(*a, str(f), self.I.get_rng(), self._replicate))]

    def fn_csn_variance(self, args, nargout):
        a, _, (f,) = self._csn_args(args, "csn_variance", tail=1, mu=False)
        return [_mat(_sn.variance(*a, str(f), self.I.get_rng(), self._replicate))]

    def fn_csn_quantile(self, args, nargout):
        a, (alph,), rest = self._csn_args(args, "csn_quantile", lead=1, tail=2)
        return [_R().col(_sn.quantile(float(_col(alph)[0]), *a, *map(str, rest), rng=self.I.get_rng(), replicate=self._replicate))]

    def fn_csn_prune_distribution(self, args, nargout):
        a, _, (tol,) = self._csn_args(args, "csn_prune_distribution", tail=1, mu=False)
        S, G, nu, D = _sn.prune(*a, float(_col(tol)[0]))
        return [_mat(S), _mat(G), _R().col(nu), _mat(D)][:max(nargout, 1)]

    def fn_rand_multivariate_csn(self, args, nargout):
        a, (n,), _ = self._csn_args(args, "rand_multivariate_csn", lead=1)
        return [_mat(_sn.rand(int(_col(n)[0]), *a, self.I.get_rng()))]

    def fn_csn_statespace_linear_transform(self, args, nargout):
        a, (G,), _ = self._csn_args(args, "csn_statespace_linear_transform", lead=1)
        mu, S, Gm, nu, D = _sn.statespace_linear_transform(np.atleast_2d(_num(G)), *a)
        return [_R().col(mu), _mat(S), _mat(Gm), _R().col(nu), _mat(D)][:max(nargout, 1)]

    def fn_mendell_elston(self, args, nargout):
        if len(args) not in (2, 3):
            raise MatlabError("Invalid call to gaussian_log_mvncdf_mendell_elston")
        cut = tuple(_col(args[2]).tolist()) if len(args) == 3 else (6.0, 38.0)
        return [_F(_sn.log_mvncdf_mendell_elston(_col(args[0]), np.atleast_2d(_num(args[1])), cut))]
