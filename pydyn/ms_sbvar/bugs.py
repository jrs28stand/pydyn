# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Places where Dynare 7.2's MS-SBVAR toolbox looks wrong and no ruling has been given yet: pydyn does as Dynare in both modes.  A key taken
out of ``AS_DYNARE`` gives the default mode the corrected behaviour; with ``replicate_dynare_bugs`` Dynare's behaviour stays.  The evidence
is in docs/MS_SBVAR.md, "Places where Dynare 7.2 looks wrong"."""
from __future__ import annotations

AS_DYNARE = {
    "restrictions_in_var_order",    # svar_identification: the columns of Qi, Ri follow the var statement, the data follow varobs
    "labels_in_var_order",          # figures: series are in varobs order, their names are taken from the var statement
    "transition_restrictions",      # markov_switching(restrictions=) never reaches the C programs, which always get "neighbours only"
    "mdd_negative",                 # ms_compute_mdd: a negative log density is not recognised, the result is -1
    "oo_ms_replaced",               # every command replaces oo_.ms by the four matrices: maxparams and the log densities are lost
    "mean_center_ignored",          # ms_compute_mdd(use_mean_center): the flag has another name in the C program
    "mdd_output_tag",               # ms_compute_mdd(output_file_tag): the C program writes under the simulation tag
    "simulation_tag_ignored",       # ms_irf, ms_forecast, ms_variance_decomposition(simulation_file_tag): the C program reads file_tag's draws
    "forecast_data_rows",           # ms_forecast(data_obs_nbr): the percentiles are cut at the wrong rows
    "forecast_figure_switch",       # sbvar(indxgforehat): stored under a name that nobody reads
    "irf_varlist",                  # ms_irf with a list of variables stops: 'var_list' undefined
    "check_with_cholesky",          # svar_global_identification_check stops after upper_cholesky or lower_cholesky
    "regime_figures_overwritten",   # regimes: the figures of all regimes have one file name
    "variance_colours",             # ms_variance_decomposition(no_error_bands): eight colours, more variables stop
    "seed_zero",                    # Dynare's default seed 0 makes the C programs seed themselves at random
    "tex_begin_figure",             # TeX files have \end{figure} without \begin{figure}
}


def as_dynare(key, model):
    """Whether Dynare's behaviour is to be reproduced at this place."""
    return key in AS_DYNARE or bool(getattr(model, "_replicate_dynare_bugs", False))
