"""Dynare bug ``kernel-density-grid-shift``: ``kernel_density_estimate.m`` bins the draws with one step more than its grid has."""
import warnings

import numpy as np
import pytest

import pydyn
from pydyn import posterior as P
from pydyn.semistructural import kde

BUG = "kernel-density-grid-shift"
# symmetric draws with mean 10, h = 0.4, 512 points: under Dynare 7.2 (Octave) the density's mean is 10.006504739
DRAWS = 10.0 + np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
DYNARE_MEAN = 10.006504739


def _mean(x, f):
    return float(np.sum(x * f) / np.sum(f))


def _bug_warnings(w):
    return [x for x in w if issubclass(x.category, pydyn.DynareBugWarning) and BUG in str(x.message)]


def test_corrected_density_is_centred_on_the_draws():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x, f = P.kernel_density_estimate(DRAWS, 0.4)
    assert _mean(x, f) == pytest.approx(10.0, abs=1e-8)
    assert len(_bug_warnings(w)) == 1
    np.testing.assert_allclose(f, np.interp(20.0 - x, x, f), rtol=0, atol=1e-4)      # symmetric, up to the linear binning
    direct = np.exp(-0.5 * ((x[:, None] - DRAWS) / 0.4) ** 2).sum(1) / (len(DRAWS) * 0.4 * np.sqrt(2 * np.pi))
    np.testing.assert_allclose(f, direct, rtol=0, atol=2e-5)


def test_replicate_is_dynares():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        x, f = P.kernel_density_estimate(DRAWS, 0.4, replicate_dynare_bugs=True)
    assert _mean(x, f) == pytest.approx(DYNARE_MEAN, abs=1e-9)
    assert len(_bug_warnings(w)) == 1
    np.testing.assert_array_equal(x, P.kernel_density_estimate(DRAWS, 0.4)[0])      # the grid's labels do not change


@pytest.mark.parametrize("replicate", [False, True])
def test_every_path_follows_the_flag(replicate):
    rng = np.random.default_rng(0)
    theta = rng.standard_normal((200, 3))
    rd = P.RepeatedDraws(theta, replicate)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pydyn.DynareBugWarning)
        one = [P.posterior_moments(theta[:, j], density=True, repeats=rd) for j in range(3)]
        many = P.posterior_moments_series(theta, density=True, repeats=rd)
        direct = [P.kernel_density_estimate(np.sort(theta[:, j]), one[j]["bandwidth"], replicate_dynare_bugs=replicate)[1]
                  for j in range(3)]
        flag = P.posterior_moments_series(theta, density=True, replicate_dynare_bugs=replicate)
        octave = kde.kernel_density_estimate(np.sort(theta[:, 0]), 0.3, steps=P._grid_steps(512, replicate))
        plain = P.kernel_density_estimate(np.sort(theta[:, 0]), 0.3, replicate_dynare_bugs=replicate)
    for j in range(3):
        np.testing.assert_array_equal(many[j]["density"], one[j]["density"])
        np.testing.assert_array_equal(one[j]["density"][:, 1], direct[j])
        np.testing.assert_array_equal(flag[j]["density"][:, 1], direct[j])          # no repeated draws here
    if octave is not None:                                                          # None without FFTW
        np.testing.assert_allclose(octave[1], plain[1], rtol=0, atol=1e-14)
