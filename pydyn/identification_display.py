# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License for more details.
"""``identification.display``: the text of an identification analysis (``matlab/+identification/display.m``)."""

from __future__ import annotations

import numpy as np

from . import matlab as _ml

TESTS = {  # key: (heading, Jacobian, meaning)
    "reducedform": ("REDUCED-FORM", "Tau", "Jacobian of steady state and reduced-form solution matrices"),
    "minimal": ("MINIMAL SYSTEM (Komunjer and Ng, 2011)", "Deltabar", "Jacobian of steady state and minimal system"),
    "spectrum": ("SPECTRUM (Qu and Tkachenko, 2012)", "Gbar", "Jacobian of mean and spectrum"),
    "moments": ("MOMENTS (Iskrev, 2010)", "J", "Jacobian of first two moments"),
}


def say(*lines):
    """One line per argument, as Dynare's ``disp`` (``""`` is ``skipline``)."""
    _ml._emit("".join(line + "\n" for line in lines))


def _num(x):
    """``num2str`` of a scalar."""
    if isinstance(x, str):
        return x
    x = float(x)
    if x == np.round(x):
        return "%d" % x
    digits = int(np.floor(np.log10(abs(x))))
    return "%.*g" % (min(max(digits + 5, 5), 16), x)


def display(sample_size, ides, names, opts):
    """``ides``: ``{"reducedform": ide, "moments": ..., "spectrum": ..., "minimal": ...}`` of one point (``sample_size`` 1) or of
    the Monte Carlo sample (arrays with one row per draw)."""
    mode = opts["analytic_derivation_mode"]
    subsets = opts["checks_via_subsets"]
    tol_rank = _num(opts["tol_rank"])
    say("  ", "Note that differences in the criteria could be due to numerical settings,",
        "numerical errors or the method used to find problematic parameter sets.", "Settings:")
    if mode == 0:
        say("    Derivation mode for Jacobians:                         Analytic using sylvester equations")
    elif mode == 1:
        say("    Derivation mode for Jacobians:                         Analytic using kronecker products")
    elif mode < 0:
        say("    Derivation mode for Jacobians:                         Numerical")
    say("    Method to find problematic parameters:                 "
        + ("Rank condition on all possible subsets" if subsets else "Nullspace and multicorrelation coefficients"),
        "    Normalize Jacobians:                                   " + ("Yes" if opts["normalize_jacobians"] == 1 else "No"),
        f"    Tolerance level for rank computations:                 {tol_rank}",
        f"    Tolerance level for selecting nonzero columns:         {opts['tol_deriv']:g}",
        f"    Tolerance level for selecting nonzero singular values: {opts['tol_sv']:g}")
    n = len(names)
    order = opts["order"]
    for key in ("reducedform", "minimal", "spectrum", "moments"):
        heading, jac, meaning = TESTS[key]
        if key == "minimal" and order > 1:
            meaning = f"Jacobian of first-order minimal system and {'second' if order == 2 else 'third'}-order accurate mean"
        if key == "spectrum" and order > 1:
            heading = "SPECTRUM (Mutschler, 2015)"
        if key == "moments" and order > 1:
            heading, jac = "MOMENTS (Mutschler, 2015)", "Mbar"
        ide = ides.get(key)
        if opts[f"no_identification_{'reducedform' if key == 'reducedform' else key}"] or not ide:
            continue
        if key == "minimal":
            state = np.ravel(ide.get("minimal_state_space", 0.0))
            if "dMINIMAL" not in ide or (state.size == 1 and state[0] == 0):
                continue
        silent = True                                          # until a warning is printed for this test
        if not subsets:
            ino = np.ravel(np.asarray(ide["ino"], float))
            ind0 = np.atleast_2d(np.asarray(ide["ind0"], float))
            jweak = np.atleast_2d(np.asarray(ide["jweak"], float))
            pair = np.atleast_2d(np.asarray(ide["jweak_pair"], float))
            effective = sample_size
            if np.any(ino) or np.any(ind0 == 0) or np.any(pair):
                silent = False
                say("", heading.upper() + ":", "    !!!WARNING!!!")
                if sample_size > 1:
                    say(f"    The rank of {jac} ({meaning}) is deficient for {int(np.count_nonzero(ino))} out of {effective} "
                        "effective MC runs!")
                else:
                    say(f"    The rank of {jac} ({meaning}) is deficient!")
                say("")
                for j in range(min(n, ind0.shape[1])):
                    zero = int(np.count_nonzero(ind0[:, j] == 0))
                    if zero:
                        say(f"    {names[j]} is not identified for {_num(100 * zero / effective)}% of MC runs!"
                            if sample_size > 1 else f"    {names[j]} is not identified!")
                # dyn_unvech(1:npairs) fills the upper triangle column by column; find() then gives the pair (larger, smaller)
                cols = ind0.shape[1]
                pairs = [(c, r) for c in range(cols) for r in range(c + 1)]
                stored = set()
                for j in range(pair.shape[1]):
                    weak = int(np.count_nonzero(pair[:, j]))
                    if weak:
                        a, b = pairs[j]
                        stored.update((a, b))
                        say(f"    [{names[a]},{names[b]}] are PAIRWISE collinear"
                            + (f" for {_num(weak / effective * 100)}% of MC runs!" if sample_size > 1 else "!"))
                for j in range(min(n, jweak.shape[1])):
                    weak = int(np.count_nonzero(jweak[:, j]))
                    if weak and j not in stored:
                        say(f"    {names[j]} is collinear w.r.t. all other parameters"
                            + (f" for {_num(weak / effective * 100)}% of MC runs!" if sample_size > 1 else "!"))
        else:
            matrix = ide[{"reducedform": "dREDUCEDFORM", "minimal": "dMINIMAL", "spectrum": "dSPECTRUM",
                          "moments": "si_dMOMENTS"}[key]]
            if ide["rank"] < np.shape(matrix)[1]:
                silent = False
                say("", heading.upper() + ":", "    !!!WARNING!!!", f"    The rank of {jac} ({meaning}) is deficient!")
                cells = list(np.ravel(ide["problpars"]))
                if all(np.size(c) == 0 for c in cells):
                    say(f"    No problematic parameter combinations with maximum dimension {len(cells)} were found. Increase "
                        "max_dim_subsets_groups.", "")
                else:
                    say(f"    Displaying problematic parameter combinations (with maximum dimension {len(cells)}):", "")
                    for size, c in enumerate(cells):
                        if np.size(c) == 0:
                            continue
                        rows = np.asarray(c).reshape(-1, 1) if size == 0 else np.atleast_2d(c)
                        for row in rows:
                            picked = ",".join(names[int(i) - 1] for i in np.ravel(row))
                            say(f"    {picked} is not identified!" if np.size(row) == 1 else f"    [{picked}] are collinear!")
        if silent:
            say("", heading.upper() + ":", f"    All parameters are identified in the {meaning} (rank({jac}) is full with tol = "
                                           f"{tol_rank}).")
    mom = ides.get("moments")
    if sample_size == 1 and opts["advanced"] and mom and "cosndMOMENTS" in mom:
        cosn, pars = np.atleast_2d(mom["cosndMOMENTS"]), mom["pars"]
        say("")
        for j in range(cosn.shape[1]):
            say("", f"Collinearity patterns with {j + 1} parameter(s)",
                "%-15s [%-*s] %10s" % ("Parameter", 16 * (j + 1), " Expl. params ", "cosn"))
            for i in range(n):
                who = np.ravel(pars[i, j])
                text = "".join(" " + "%-15s" % ("--" if np.isnan(who[k]) else names[int(who[k]) - 1]) for k in range(j + 1))
                say("%-15s [%s] %14.7f" % (names[i], text, cosn[i, j]))
