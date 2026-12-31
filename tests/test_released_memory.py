"""A finished run whose results are dropped leaves the memory: nothing in pydyn's tables keeps its model."""
import copy
import gc
import pickle
import warnings
import weakref

import numpy as np
import pytest

import pydyn
from pydyn import _ckernel
from pydyn import _quick_solution as qs

needs_kernels = pytest.mark.skipif(_ckernel.lib() is None, reason="no compiled kernels")       # (the quick solution is theirs)

MOD = """var y x; varexo e; parameters rho; rho = 0.9;
model; y = 0.5*y(+1) + x; x = rho*x(-1) + e; end;
steady_state_model; x = 0; y = 0; end;
shocks; var e; stderr 1; end;
stoch_simul(order=1, irf=0, noprint);
"""


@needs_kernels
def test_models_are_not_kept(tmp_path, monkeypatch):
    (tmp_path / "r.mod").write_text(MOD)
    monkeypatch.chdir(tmp_path)
    alive = []
    for _ in range(3):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = pydyn.dynare("r.mod")
        assert qs.steady_and_jacobian(res.model, res.model.params) is not None         # (the table that kept them all)
        alive.append(weakref.ref(res.model))
        del res
    gc.collect()
    assert [r() is None for r in alive[:2]] == [True] * 2                              # (the last run stands until the next one)


@needs_kernels
def test_a_copied_model_has_its_own_quick_solution(tmp_path):
    (tmp_path / "r.mod").write_text(MOD)
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "r.mod"))
    pydyn.perturbation.first_order(m)                                                               # (needed once before the short way is taken)
    a = qs.steady_and_jacobian(m, m.params)
    other = copy.copy(m)
    b = qs.steady_and_jacobian(other, m.params)
    assert other._quick_of_model.model is other and m._quick_of_model.model is m
    assert all(np.array_equal(u, v) for u, v in zip(a, b))
    assert pickle.loads(pickle.dumps(m._quick_of_model)) is None
