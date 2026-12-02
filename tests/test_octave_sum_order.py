# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""Sums that Dynare's MATLAB code takes with ``sum`` (left to right under Octave); numpy's pairwise ``sum`` rounds a few ulp
differently for eight or more terms.  The Kalman filter likelihood is then bit for bit Octave's (Dynare 7.2 under Octave 8.4,
fs2000_uncorr_ME at its initial parameters: LIK = 339.8214920428276 with per-period terms equal on all 200 periods)."""
import numpy as np

from pydyn import kalman
from pydyn.priors import Prior


def test_kalman_likelihood_is_the_left_to_right_sum_of_the_periods():
    rng = np.random.default_rng(3)
    n, p, T = 4, 2, 200
    A = rng.normal(size=(n, n))
    Tm = 0.6 * A / np.max(np.abs(np.linalg.eigvals(A)))
    QQ = 0.01 * np.eye(n)
    H = 0.001 * np.eye(p)
    z = np.array([0, 2])
    Y = rng.normal(size=(p, T)) * 0.1
    P = np.linalg.solve(np.eye(n * n) - np.kron(Tm, Tm), QQ.reshape(-1)).reshape(n, n)
    lik, per = kalman.kalman_filter(Y, np.zeros(n), P, Tm, QQ, H, z, return_lik=True)
    seq = 0.0
    for v in per:
        seq += v
    assert lik == seq


def test_log_prior_adds_the_shapes_group_by_group_as_priordens():
    """priordens.m: beta, gamma, normal, inverse gamma 1, uniform, inverse gamma 2, Weibull, each ``sum`` left to right."""
    pr = Prior(["normal_pdf", "beta_pdf", "inv_gamma_pdf", "gamma_pdf", "normal_pdf", "beta_pdf", "inv_gamma_pdf", "normal_pdf", "beta_pdf"],
               [0.1, 0.5, 0.01, 0.5, 0.2, 0.4, 0.02, 0.3, 0.6], [0.05, 0.1, 2.0, 0.1, 0.05, 0.1, 2.0, 0.05, 0.1])
    x = np.array([0.12, 0.49, 0.011, 0.52, 0.19, 0.41, 0.021, 0.31, 0.58])
    each = pr.logpdf_each(x)
    tot = 0.0
    for sh in (1, 2, 3, 4, 5, 6, 8):
        g = 0.0
        for v in each[pr.shape == sh]:
            g += v
        if np.any(pr.shape == sh):
            tot = tot + g
    assert pr.logpdf(x) == tot
