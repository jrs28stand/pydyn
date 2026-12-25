# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Places where Dynare 7.2's tools for heterogeneous agents look wrong and no ruling has been given yet: pydyn does as Dynare in both modes.
A key taken out of ``AS_DYNARE`` gives the default mode the corrected behaviour; with ``replicate_dynare_bugs`` Dynare's behaviour stays.
The evidence is in docs/HETEROGENEITY.md, "Places where Dynare 7.2 looks wrong"."""
from __future__ import annotations

AS_DYNARE = {
    "het_lagged_input_stops",           # solve.m stops with an index error if an aggregate variable has a lag in the agents' equations only
    "het_time_iteration_unconverged",   # compute_steady_state: policies that have not converged are accepted without a word
    "het_nan_residuals_pass",           # load_steady_state: NaN residuals pass the check against tolf
    "het_irf_correlated_shocks",        # simulate_irfs: the shocks correlated with the impulse stay at zero, unlike in stoch_simul
    "het_news_last_shock_lost",         # simulate_news_shocks: a model with leads loses the last period of the shocks
    "het_irf_shocks_in_simulation",     # simulate: irf_shocks also removes shocks from the random path
    "het_dr_j_overwritten",             # solve.m: oo_.heterogeneity.dr.J keeps one entry where a variable has several dates
    "het_top_of_grid_derivative",       # compute_expected_dx, compute_curlyDs: two states or more: no derivative where a choice is at the last grid point
    "het_steady_state_operator",        # load_steady_state: STEADY_STATE() stops with an index error
    "het_d_grid_row",                   # check_steady_state_input: a grid taken from pol.grids stays a row and stops the run
}


def as_dynare(key, model):
    """Whether Dynare's behaviour is to be reproduced at this place."""
    return key in AS_DYNARE or bool(getattr(model, "_replicate_dynare_bugs", False))
