# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""The block optimiser of the tailored random block Metropolis-Hastings sampler (``posterior_sampler_options('mode_compute', ...)``).

``dynare_minimize_objective.m`` runs every ``mode_compute`` on each block in Dynare; pydyn runs the optimiser it implements
(:class:`pydyn.estimation.BlockEstimation` goes through :meth:`Estimation.mode`).  ``tests/data/tarb/tarb_*.mod`` are short TaRB runs
of the fs2000 model (6 draws, 2 chains) with one block optimiser each and small ``optim`` settings; ``octave_reference.json``
holds ``oo_.posterior_mean`` of the same runs under Octave 8.4 + Dynare 7.2 (as ``num2hex``), which pydyn reproduces to rounding noise
(relative 1e-9 here; the acceptance verdicts of the acceptance suite are all `match`).  ``mode_compute=6`` and ``101`` fail in Dynare itself (see below); pydyn raises Dynare's messages.
"""
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import samplers
from pydyn.estimation import BlockEstimation, EstimationError

pytestmark = pytest.mark.octave_exact

DATA = Path(__file__).resolve().parent / "data" / "tarb"
REF = json.loads((DATA / "octave_reference.json").read_text())


def _hex(v):
    return struct.pack(">d", float(v)).hex()


def _run(tmp_path, name, **kw):
    for f in DATA.iterdir():
        if f.suffix in (".mod", ".inc") or f.name == "fsdat_simul.m":
            shutil.copy(f, tmp_path / f.name)
    return pydyn.dynare(str(tmp_path / f"{name}.mod"), **kw)


# fmincon, simulated annealing, fminunc, newrat, fminsearch (7), Nelder-Mead (8), CMA-ES, simpsa
@pytest.mark.parametrize("name", ["tarb_1", "tarb_2", "tarb_3", "tarb_5", "tarb_7", "tarb_7_est_optim", "tarb_8", "tarb_9", "tarb_10"])
def test_tarb_block_optimiser_is_dynares(tmp_path, name):
    """The posterior means of the chain equal Dynare's under Octave: every block's optimum (hence proposal)
    and every acceptance is the same.  ``tarb_7_est_optim`` takes the optimiser's options from ``estimation(optim=...)`` as
    Dynare does when the sampler gives none; ``tarb_5`` (newrat) needs the per-observation contributions of the full
    parameter vector, as ``dsge_likelihood`` returns them through ``TaRB_optimizer_wrapper``."""
    # simpsa (10) has a believed Dynare bug that pydyn corrects by default; the reference is Dynare's behaviour
    r = _run(tmp_path, name, replicate_dynare_bugs=True)
    pm = r.oo_["posterior_mean"]
    got = {}
    for grp in ("parameters", "shocks_std"):
        for k, v in pm[grp].items():
            got[k] = _hex(np.ravel(v)[0])
    ref = {k: struct.unpack(">d", bytes.fromhex(v))[0] for k, v in REF[name]["posterior_mean"].items()}
    assert set(got) == set(ref)
    # the means of the chain agree to rounding noise of the optimisers (<= 1e-12 relative in the runs; the acceptances are the same)
    for k in ref:
        assert struct.unpack(">d", bytes.fromhex(got[k]))[0] == pytest.approx(ref[k], rel=1e-9, abs=0), k


def test_mode_compute_6_in_a_block_fails_as_in_dynare_when_replicating(tmp_path):
    """gmhmaxlik multiplies its ``n x n`` covariance by the block's start vector: Dynare stops (also for the full set only
    when the block is the whole vector; the blocks here are smaller)."""
    with pytest.warns(pydyn.DynareBugWarning, match="tarb-gmhmaxlik-full-prior-vector"):
        with pytest.raises(Exception, match=r"operator \*: nonconformant arguments \(op1 is 9x9, op2 is 2x1\)"):
            _run(tmp_path, "tarb_6", replicate_dynare_bugs=True)


def test_solvopt_on_one_parameter_fails_as_in_dynare_when_replicating(tmp_path):
    with pytest.warns(pydyn.DynareBugWarning, match="solvopt-one-parameter"):
        with pytest.raises(Exception, match=r"'f' undefined near line 1, column 13"):
            _run(tmp_path, "tarb_101", replicate_dynare_bugs=True)


@pytest.mark.parametrize("mc", [0, 11, 12, 13, 102, "foo", 4.5])
def test_values_pydyn_does_not_implement_are_refused(mc):
    with pytest.raises(NotImplementedError, match="TaRB with mode_compute="):
        samplers._tarb_block_minimizer(object(), {"mode_compute": mc}, mc)


def test_the_implemented_values_are_listed():
    assert samplers.TARB_BLOCK_OPTIMISERS == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 101)


def test_use_parallel_in_the_block_options_is_refused(tmp_path):
    from pydyn.estimation import refuse_use_parallel  # noqa: F401  (the refusal is shared with Estimation.mode)
    src = (DATA / "tarb_7.mod").read_text().replace("('MaxIter', 30)", "('MaxIter', 30, 'UseParallel', true)")
    assert "UseParallel" in src
    for f in DATA.iterdir():
        if f.suffix == ".inc" or f.name == "fsdat_simul.m":
            shutil.copy(f, tmp_path / f.name)
    (tmp_path / "tarb_up.mod").write_text(src)
    with pytest.raises(Exception, match="UseParallel"):
        pydyn.dynare(str(tmp_path / "tarb_up.mod"))


def test_block_estimation_is_a_problem_of_the_block():
    class P:
        model = None
        options = {"optim": ""}
        prior = None
        last_info = 0
        last_code = 0
        last_penalty = 0.0

    calls = []

    def fun(v):
        calls.append(np.array(v))
        return float(np.sum((v - 1.0) ** 2)), 0, 0.0

    b = BlockEstimation(P(), fun, np.zeros(2), -np.ones(2), 3 * np.ones(2))
    assert b.n == 2 and b._block
    assert b.objective([1.0, 1.0])[0] == 0.0
    assert b.log_posterior([2.0, 1.0]) == -1.0


def _bug_warnings(w, bug):
    return [x for x in w if issubclass(x.category, pydyn.DynareBugWarning) and bug in str(x.message)]


@pytest.mark.parametrize("name, bug", [("tarb_6", "tarb-gmhmaxlik-full-prior-vector"), ("tarb_101", "solvopt-one-parameter")])
def test_the_two_dynare_failures_are_corrected_by_default(tmp_path, name, bug):
    """Registered Dynare bugs: Dynare stops (replicate mode, tests above); by default the run completes, warns once, and
    the chain is sensible (finite means inside the prior's support)."""
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = _run(tmp_path, name)
    assert len(_bug_warnings(w, bug)) == 1
    pm = r.oo_["posterior_mean"]["parameters"]
    assert all(np.isfinite(float(v)) for v in pm.values())
    assert 0.2 < float(pm["alp"]) < 0.5 and 0.9 < float(pm["bet"]) < 1.0


def test_the_corrected_block_modes_are_those_of_the_other_optimisers(tmp_path):
    """No Octave reference exists for the corrected paths: the block optimum of gmhmaxlik (blocks of 2 parameters, full prior
    vector of 9 given to Dynare) and of solvopt (a block of one parameter) is close to newrat's and fminsearch's from the same
    start (the conditional modes of fs2000 at the posterior mode)."""
    import warnings
    from pydyn.octave_rng import OctaveRandom
    warnings.simplefilter("ignore")
    r = _run(tmp_path, "tarb_5")
    est, th = r._est_ctx["est"], np.array(r._est_ctx["mode"].x)

    def block(mc, idx, optim, start):
        run = samplers._tarb_block_minimizer(est, {"mode_compute": mc, "optim_opt": optim}, mc)

        def wr(v):
            x = th.copy()
            x[idx] = v
            return x
        return run(lambda v: est.objective(wr(v), bounds=(est.lb, est.ub)), start, np.array(idx), OctaveRandom(5), [0],
                   bounds=(est.lb[idx], est.ub[idx]), assemble=wr, kernel_bounds=(est.lb, est.ub))[0]
    o6 = {"NumberOfMh": 2, "ncov-mh": 500, "nscale-mh": 1000, "nclimb-mh": 500}
    for idx in ([0, 1], [5, 7]):
        start = th[idx] * 1.02
        ref = block(5, idx, {"MaxIter": 200}, start)
        np.testing.assert_allclose(block(6, idx, o6, start), ref, rtol=1e-2)
        np.testing.assert_allclose(block(101, idx, {"MaxIter": 200}, start), ref, rtol=1e-4)
    start = th[[2]] * 1.02
    np.testing.assert_allclose(block(101, [2], {"MaxIter": 200}, start), block(7, [2], {"MaxIter": 300}, start), rtol=1e-4)


def _one(tmp_path, name, **kw):
    for f in DATA.iterdir():
        if f.suffix in (".mod", ".inc") or f.name == "fsdat_simul.m":
            shutil.copy(f, tmp_path / f.name)
    return pydyn.dynare(str(tmp_path / f"{name}.mod"), **kw)


def test_solvopt_on_a_one_parameter_estimation_is_the_same_bug(tmp_path):
    """Octave 8.4 + Dynare 7.2 stops with ``'f' undefined near line 1, column 13`` for ``estimation`` of one parameter with
    mode_compute=101 (checked, tests/data/tarb/solvopt_one.mod); pydyn replicates it, and by default finds the mode
    csminwel finds."""
    with pytest.raises(Exception, match=r"'f' undefined near line 1, column 13"):
        _one(tmp_path, "solvopt_one", replicate_dynare_bugs=True)
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r1 = _one(tmp_path, "solvopt_one")
    assert len(_bug_warnings(w, "solvopt-one-parameter")) == 1
    r4 = _one(tmp_path, "solvopt_one_4")
    a = float(np.ravel(r1.oo_["posterior"]["optimization"]["mode"])[0])
    b = float(np.ravel(r4.oo_["posterior"]["optimization"]["mode"])[0])
    assert a == pytest.approx(b, rel=1e-4)
