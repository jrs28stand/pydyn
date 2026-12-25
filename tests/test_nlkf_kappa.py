"""unscented_kappa of nlkf on large models: negative values, the bound, the advice (docs/NONLINEAR_FILTERS.md)."""
import math
import warnings

import numpy as np
import pytest

import pydyn
from pydyn.estimation import EstimationError
from pydyn.nonlinear_estimation import NlkfSpreadAdvice, NonlinearEstimation

MOD = """
var a k y;
varexo e {extra_names};
parameters rho alpha nul;
rho = 0.9; alpha = 0.33; nul = 0;
model;
a = rho*a(-1) + e {extra_terms};
exp(k) = 0.9*exp(k(-1)) + 0.1*exp(a + alpha*k(-1));
exp(y) = 0.5*exp(y(+1)) + 0.5*exp(2*a + alpha*k(-1));
end;
initval; a = 0; k = 0; y = 0; end;
shocks; var e; stderr 0.1; {extra_variances} end;
estimated_params; rho, 0.9; stderr y, 0.05; end;
varobs y;
"""
DATA = 0.25 * np.sin(np.arange(1, 41) / 3.0) + 0.1 * np.cos(np.arange(1, 41) * 1.7)


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    out = {}
    for k in (0, 4, 16):
        z = [f"z{i}" for i in range(k)]
        f = tmp_path_factory.mktemp("kappa") / "m.mod"
        f.write_text(MOD.format(extra_names=" ".join(z), extra_terms="".join(f" + nul*{v}" for v in z),
                                extra_variances=" ".join(f"var {v}; stderr 0.1;" for v in z)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[k] = pydyn.Model(pydyn.run_preprocessor(f))
    return out


def loglik(model, replicate=False, **options):
    model._replicate_dynare_bugs = replicate
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        est = NonlinearEstimation(model, {"y": DATA}, filter_algorithm="nlkf", order=2, **options)
        value = est.log_likelihood(np.array([0.9, 0.05]))
    return value, [str(x.message) for x in w if x.category is NlkfSpreadAdvice]


def test_irrelevant_shocks(models):
    default, rule, allowed = [], [], []
    for k, m in models.items():
        n = 2 + 1 + k                                              # states a, k and all shocks
        default.append(loglik(m)[0])
        value, advice = loglik(m, unscented_kappa=3 - n)
        rule.append(value)
        assert not advice
        allowed.append(loglik(m, unscented_alpha=math.sqrt(3 / (n + 1)), unscented_beta=1 + 3 / (n + 1))[0])
    assert np.ptp(rule) < 1e-8
    np.testing.assert_allclose(allowed, rule, rtol=0, atol=1e-8)
    assert abs(default[2] - default[0]) > 1e-3                     # the default does depend on them
    other = loglik(models[4], particle_filter_options="'unscented_kappa',-4")[0]
    assert other == loglik(models[4], unscented_kappa=-4)[0]


def test_advice(models):
    assert not loglik(models[0])[1]                                # n = 3
    advice = loglik(models[4])[1]                                  # n = 7
    assert len(advice) == 1 and "unscented_kappa = -4 " in advice[0] and "sqrt(3/8)" in advice[0]
    assert not loglik(models[4], replicate=True)[1]
    assert not loglik(models[4], unscented_alpha=0.8)[1]
    assert not loglik(models[4], proposal_approximation="cubature")[1]


def test_bound_and_dynare_check(models):
    with pytest.raises(EstimationError, match="greater than -7"):
        loglik(models[4], unscented_kappa=-7)
    with pytest.raises(EstimationError, match="takes a positive argument"):
        loglik(models[4], replicate=True, particle_filter_options="'unscented_kappa',-4")
    # options_.particle.unscented.kappa is unchecked in Dynare
    assert np.isfinite(loglik(models[4], replicate=True, **{"particle.unscented.kappa": -4.0})[0])
