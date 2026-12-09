"""Octave-exact analytic derivatives (pydyn.analytic_derivation_octave) and the fixes found while tracing the analytic-gradient
acceptance files call by call against Dynare 7.2 / Octave 8.4.

The estimation score is checked to the last bit in tests/test_analytic_derivation.py (Octave mode); here: the OSR objective
with ``analytic_derivation`` (osr/objective.m: get_perturbation_params_derivs, pruned_state_space_system, Var_y + E_y*E_y'),
the repair of the preprocessor's parameter-derivative JSON, ``cmaes.m``'s ``rand(10,1)`` and ``ispd`` with Octave's chol.
"""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import reflapack, optimal_policy as op
from pydyn import analytic_derivation_octave as ado

DATA = Path(__file__).resolve().parent / "data" / "osr_ad"
pytestmark = [pytest.mark.filterwarnings("ignore"),
              pytest.mark.skipif(not reflapack.available(), reason="Octave mode needs the reference BLAS/LAPACK")]


def test_osr_analytic_objective_is_octaves_bit_for_bit(tmp_path, monkeypatch):
    """osr(analytic_derivation): loss and gradient of osr.objective at five points of Octave's csminwel path (calls 1, 3, 6, 21
    and 41 of optimal_policy/OSR/osr_objective_correctness_anal_deriv.mod, logged in osr/objective.m)."""
    ref = np.load(DATA / "octave_osr_objective.npz")
    shutil.copy(DATA / "osr_objective_correctness_anal_deriv.mod", tmp_path)
    seen = []
    call = op._OSRProblem.__call__

    def logged(self, x):
        r = call(self, x)
        g = getattr(self, "_ad_last", None)
        seen.append((np.array(x, float), r[0], None if g is None else np.array(g[1])))
        return r
    monkeypatch.setattr(op._OSRProblem, "__call__", logged)
    with reflapack.octave_exact(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            pydyn.dynare(str(tmp_path / "osr_objective_correctness_anal_deriv.mod"), replicate_dynare_bugs=True)
        except Exception:                                   # noqa: BLE001 - only the first calls matter here
            pass
    calls = [c for c in seen if c[1] != 1e8]
    for k, x, f, g in zip((0, 2, 5, 20, 40), ref["X"], ref["F"], ref["G"]):
        cx, cf, cg = calls[k]
        np.testing.assert_array_equal(cx, x)
        assert cf == f
        np.testing.assert_array_equal(cg, g)


def test_params_derivs_json_repair(tmp_path):
    """Dynare 7.2's params_derivs JSON: no comma between a temporary-term list and the next key, empty elements where a group
    has no temporary terms; duplicate keys are kept in order."""
    p = tmp_path / "params_derivs.json"
    p.write_text('{"m": {"model_local_variables": [], , "temporary_terms_all": [{"temporary_term": "T1", "value": "a"}]'
                 '"temporary_terms_all": [{"temporary_term": "T2", "value": "T1*b"}]"deriv_wrt_params": {"entries": []}}}')
    block = ado._read_json(p)
    keys = [k for k, _ in block]
    assert keys == ["model_local_variables", "temporary_terms_all", "temporary_terms_all", "deriv_wrt_params"]


def test_cmaes_draws_its_default_start_first():
    """cmaes.m evaluates definput.xstart = rand(10,1) before anything else: the uniform stream moves by 10 numbers."""
    from pydyn.octave_rng import OctaveRandom
    from pydyn.cmaes import cmaes, cmaes_options
    a, b = OctaveRandom(), OctaveRandom()
    opts = cmaes_options(silent=True)
    opts["MaxIter"] = 2
    cmaes(lambda x: float(np.sum(x ** 2)), np.ones(2), 0.3, opts, a)
    b.rand((10, 1))
    np.testing.assert_array_equal(a.rand((5, 1)), b.rand((5, 1)))


def test_ispd_uses_octaves_chol_in_octave_mode():
    """A correlation of exactly -1 (a bound of the prior): whether chol succeeds depends on the last bit, Octave's dpotrf
    on the upper triangle decides (check_bounds_and_definiteness_estimation.m: info 43)."""
    from pydyn.estimation import _ispd
    sd = np.array([0.0219136, 0.0197822])
    C = np.array([[1.0, -1.0], [-1.0, 1.0]])
    Q = (sd[:, None] * C) * sd[None, :]
    with reflapack.octave_exact():
        assert _ispd(Q) == (reflapack.chol(Q)[1] == 0)


def test_prior_second_derivatives_match_differences_of_the_first():
    """priordens.m's d2lprior (lpdfgbeta, lpdfgam, lpdfnorm, lpdfig1, lpdfig2, lpdfgweibull) against central differences of
    Prior.dlogpdf."""
    from pydyn.priors import Prior
    from pydyn import analytic_hessian as ah

    class P(Prior):
        def __init__(self):
            self.shape = np.array([8, 8, 4, 6, 1, 2, 3])
            self.p3 = np.array([0., 0.5, 0, 0, 0, 0, 0])
            self.p4 = np.array([np.inf, np.inf, np.inf, np.inf, 1, np.inf, np.inf])
            self.p6 = np.array([2.0, 1.5, 0.01, 0.02, 2., 3., 0.1])
            self.p7 = np.array([1.0, 2.0, 4., 5., 3., 0.5, 0.2])

        def __len__(self):
            return 7
    p = P()
    x = np.array([0.7, 1.9, 0.3, 0.4, 0.3, 1.2, 0.05])
    d2 = ah.prior_d2(p, x)
    h = 1e-6
    num = np.array([(p.dlogpdf(x + h * np.eye(7)[i])[i] - p.dlogpdf(x - h * np.eye(7)[i])[i]) / (2 * h) for i in range(7)])
    np.testing.assert_allclose(d2, num, rtol=1e-7)
