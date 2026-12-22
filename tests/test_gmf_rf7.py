# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf7, item 7: ``filter_algorithm=gmf`` (Gaussian mixture filter, sigma-point approximations of the distribution).
reference/rf7/gmf/gm.mod is Dynare's particle/dsge_base_gmf.mod with ``options_.debug`` (the likelihood at the initial values is
kept in ``oo_.likelihood_at_initial_parameters``); ``res.mat`` holds the three values of Dynare 7.2 / Octave 8.4."""
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

REF = Path(__file__).resolve().parent.parent / "reference" / "rf7" / "gmf"


def test_gmf_likelihood_matches_octave(tmp_path):
    for f in ("gm.mod", "dsge_base.inc", "mysample.m"):
        shutil.copy(REF / f, tmp_path)
    pydyn.dynare(tmp_path / "gm.mod", replicate_dynare_bugs=True)        # the corrected filter gives another likelihood
    ours = loadmat(tmp_path / "res.mat")["lik"].ravel()
    ref = loadmat(REF / "res.mat")["lik"].ravel()
    np.testing.assert_allclose(ours, ref, rtol=1e-9)


def test_gmf_montecarlo_distribution_is_refused_as_in_dynare(tmp_path):
    from pydyn import nonlinear_filters as nlf
    rf = None
    opts = nlf.ParticleOptions(filter_algorithm="gmf", distribution_approximation="montecarlo", replicate_bugs=True)
    with pytest.raises(NotImplementedError):
        nlf.gaussian_mixture_filter(rf, np.zeros((1, 1)), 1, opts, None)
