# This file is part of pydyn.
#
# It follows matlab/ms-sbvar/{ms_sbvar_setup,ms_write_markov_file,check_datafile_years_assigned}.m of Dynare 7.2 (Copyright (C) 2011-2026
# Dynare Team) and contrib/ms-sbvar/TZcode/MatlabFiles/fn_fprintmatrix.m (Copyright (C) 1997-2012 Tao Zha), GPL-3.0-or-later, modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The two input files of the C programs: ``matlab_<tag>.prn`` (:func:`matlab_file`: data, prior, restrictions and starting values, from
``ms_sbvar_setup.m``) and ``<tag>_markov_file.dat`` (:func:`markov_file`: the Markov chains and what they control, ``ms_write_markov_file.m``)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..matlab import MatlabError


@dataclass
class Chain:
    """``options_.ms.ms_chain(i)``: the expected duration of each regime, and the equations whose coefficients and variances the chain
    controls (1-based numbers, ``"ALL"`` or none)."""
    durations: list
    coefficients: object = field(default_factory=list)
    variances: object = field(default_factory=list)
    #: for each regime of today the regimes it can go to tomorrow (0-based); None: Dynare's rule, only the neighbours
    targets: list = None

    def restrict(self, rows):
        """The restrictions ``[today, tomorrow, probability]`` of ``markov_switching`` on the transition matrix.  The C programs can fix a
        probability at 0 only (a column's free probabilities are a selection of its entries)."""
        n = len(self.durations)
        out = [set(range(n)) for _ in range(n)]
        for today, tomorrow, p in rows:
            if today not in range(1, n + 1) or tomorrow not in range(1, n + 1):
                raise MatlabError(f"markov_switching: restriction [{today:g}, {tomorrow:g}, {p:g}]: the regimes are numbered 1 to {n}")
            if p == 1:
                out[int(today) - 1] &= {int(tomorrow) - 1}
            elif p == 0:
                out[int(today) - 1] -= {int(tomorrow) - 1}
            else:
                raise MatlabError(f"markov_switching: the C programs cannot fix a transition probability at {p:g}, only at 0 or 1")
        if not all(out):
            raise MatlabError("markov_switching: the restrictions leave a regime without a transition")
        self.targets = [sorted(t) for t in out]


def sample_dates(nobs, freq, year, subperiod, final_year, final_subperiod):
    """``check_datafile_years_assigned.m``: the last year and subperiod of the sample."""
    if year is None:
        raise MatlabError("Must set initial_year option")
    if final_year is None:
        return year + (nobs - 1) // freq, (subperiod + nobs - 2) % freq + 1
    return final_year, freq if final_subperiod is None else final_subperiod


def sample(data, freq, year, subperiod, final_year, final_subperiod):
    """The rows of ``data`` from the first period to the last one."""
    n = (final_year - year) * freq + (final_subperiod - subperiod + 1)
    if n > len(data):
        raise MatlabError(f"index ({n},_): out of bound; value {n} out of bound {len(data)} (the sample to {final_year}:{final_subperiod} is longer "
                          "than the data)")
    if n <= 0:
        raise MatlabError("the sample is empty: the last period lies before the first")
    z = data[:n]
    if np.isnan(z).any():
        raise MatlabError("some data for estimation period are unavailable.")
    return z


def _matrix(M, integer=False):
    f = " %d " if integer else " %.16e "
    return "".join("".join(f % v for v in row) + "\n" for row in np.atleast_2d(M)) + "\n\n"


def _plain(M):
    return "".join("".join(" %20.15f " % v for v in row) + "\n" for row in M) + "\n\n"


def matlab_file(est, nlags, alpha, beta, gsig2_lmdm, specification):
    """The text of ``matlab_<tag>.prn`` for a :class:`pydyn.ms_sbvar.numerics.Estimate`."""
    d = est.data
    n0, npar = [u.shape[1] for u in est.U], [v.shape[1] for v in est.V]
    head = "\n//== %s ==//\n"
    out = []
    for text, v in (("gxia: alpha parameter for gamma prior of xi", alpha), ("gxib: beta parameter for gamma prior of xi", beta),
                    ("glamdasig: sigma parameter for normal prior of lamda", math.sqrt(gsig2_lmdm))):
        out.append(head % text + " %20.15f " % v + "\n\n")
    out.append(head % "lags, nvar, nStates, T" + " %d  %d  %d  %d\n\n\n" % (nlags, d.nvar, -1, d.fss))
    out.append(head % "A0hat: nvar-by-nvar" + _matrix(est.A0))
    out.append(head % "Aphat: ncoef(lags*nvar+1)-by-nvar" + _matrix(est.Aplus))
    out.append(head % "n0const: nvar-by-1" + _matrix(n0, True))
    out.append(head % "npconst: nvar-by-1" + _matrix(npar, True))
    out.append(head % "Specification (0=default  1=Sims-Zha  2=Random Walk)" + "%d\n\n" % specification)
    out.append(head % "Uiconst: cell(nvar,1) and nvar-by-n0const(i) for the ith cell (equation)" + "".join(map(_matrix, est.U)))
    out.append(head % "Viconst: cell(nvar,1) and ncoef-by-n0const(i) for the ith cell (equation)" + "".join(map(_matrix, est.V)))
    out.append(head % "H0barconstcell: cell(nvar,1) and n-by-n for the ith cell (equation)" + _matrix(est.H0) * d.nvar)
    out.append(head % "Hpbarconstcell: cell(nvar,1) and ncoef-by-ncoef for the ith cell (equation)" + _matrix(est.Hp) * d.nvar)
    out.append(head % "Xright -- X: T-by-ncoef" + _plain(d.phi))
    out.append(head % "Yleft -- Y: T-by-nvar" + _plain(d.y))
    return "".join(out)


def column_restrictions(n, i):
    """The ``n``-by-2 matrix that ties column ``i`` of the transition matrix to two free probabilities: only moves to a neighbouring regime."""
    M = np.zeros((n, 2))
    if i == 0:
        M[np.arange(min(n, 2)), np.arange(min(n, 2))] = 1.0
    elif i == n - 1:
        M[n - 2, 0] = M[n - 1, 1] = 1.0
    else:
        M[[i - 1, i + 1], 0] = 0.5
        M[i, 1] = 1.0
    return M


def markov_file(chains, nvar, nlags, log=lambda *_: None):
    """The text of ``<tag>_markov_file.dat``."""
    out = ["//== Markov State Variables with Simple Restrictions ==//\n\n//== Number Observations ==//\n0\n\n"
           "//== Number independent state variables ==//\n%d\n\n" % len(chains)]
    for c, chain in enumerate(chains, 1):
        n = len(chain.durations)
        if n == 0:
            raise MatlabError(f"Chain {c} does not feature any regime states. Did you forget to specify them?")
        out.append("//== Number of states for state_variable[%d] ==//\n%d\n\n//== Transition matrix prior for state_variable[%d] ==//\n" % (c, n, c))
        Alpha = np.ones((n, n))
        for i, duration in enumerate(chain.durations):
            with np.errstate(all="ignore"):
                p = 1 - 1 / np.float64(duration)
                Alpha[i, i] = p * (n - 1) / (1 - p)
                if chain.targets is not None and i in chain.targets[i] and len(chain.targets[i]) > 1:
                    # fewer moves than n: the prior mean of staying keeps the declared duration
                    Alpha[i, i] = p * (len(chain.targets[i]) - 1) / (1 - p)
            out.append("".join("%22.16f" % v for v in Alpha[i]) + "\n")
        columns = [column_restrictions(n, i) for i in range(n)] if chain.targets is None else [np.eye(n)[:, t] for t in chain.targets]
        out.append("\n//== Dirichlet dimensions for state_variable[%d] ==//\n" % c + "".join("%d " % M.shape[1] for M in columns) + "\n\n"
                   "//== Column restrictions for state_variable[%d] ==//\n" % c)
        for M in columns:
            out.append("".join("".join("%f " % v for v in r) + "\n" for r in M) + "\n")
    out.append("//== Number Variables ==//\n%d\n\n//== Number Lags ==//\n%d\n\n//== Exogenous Variables ==//\n1\n\n" % (nvar, nlags))

    def table(what):
        return "".join("".join("%d " % (which == "ALL" or eq in which) for which in (getattr(c, what) for c in chains)) + "\n"
                       for eq in range(1, nvar + 1))
    out.append("//== Controlling states variables for coefficients ==//\n" + table("coefficients"))
    out.append("\n//== Controlling states variables for variance ==//\n" + table("variances"))
    return "".join(out)
