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


def test_mode_compute_6_in_a_block_fails_as_in_dynare(tmp_path):
    """gmhmaxlik multiplies its ``n x n`` covariance by the block's start vector: Dynare stops (also for the full set only
    when the block is the whole vector; the blocks here are smaller)."""
    with pytest.raises(Exception, match=r"operator \*: nonconformant arguments \(op1 is 9x9, op2 is 2x1\)"):
        _run(tmp_path, "tarb_6")


def test_solvopt_on_one_parameter_fails_as_in_dynare(tmp_path):
    with pytest.raises(Exception, match=r"'f' undefined near line 1, column 13"):
        _run(tmp_path, "tarb_101")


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
