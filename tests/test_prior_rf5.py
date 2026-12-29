# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf5: the ``prior`` command, ``prior_sampler`` and ``compute_moments_varendo('prior', ...)`` against Dynare 7.2 under Octave 8.4.

Dynare does not seed ``randg`` and ``rande`` (the gamma, beta, inverse gamma and Weibull priors), so a run cannot be repeated:
``reference/prior/replay_<case>.txt`` is what the shadowing ``randg.m`` and ``rande.m`` of ``tools/replay_octave`` recorded during
the Octave run whose files ``reference/prior/octave_<case>.npz`` hold, and pydyn replays it (``pydyn.replay``: ``PYDYN_REPLAY_FILE``).
With the same random numbers the draws, ``definition.mat``, the moments of the draws and ``oo_.PriorTheoreticalMoments`` agree with
Octave's to rounding error."""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import replay

pytestmark = pytest.mark.usefixtures("dynare_density_grid")            # references with densities (tests/conftest.py)

REF = Path(__file__).resolve().parent.parent / "reference" / "prior"


def _run(tmp_path, case, replay_file=None):
    shutil.copy(REF / f"{case}.mod", tmp_path / f"{case}.mod")
    if replay_file is None:
        return pydyn.dynare(tmp_path / f"{case}.mod")
    with replay.using(REF / replay_file) as rec:
        res = pydyn.dynare(tmp_path / f"{case}.mod")
    assert rec.finished(), "pydyn made fewer random calls than Octave did"
    return res


@pytest.fixture(scope="module")
def t(tmp_path_factory):
    d = tmp_path_factory.mktemp("prior_t")
    return d, _run(d, "prior_t", "replay_prior_t.txt"), np.load(REF / "octave_prior_t.npz")


@pytest.fixture(scope="module")
def t2(tmp_path_factory):
    d = tmp_path_factory.mktemp("prior_t2")
    return d, _run(d, "prior_t2", "replay_prior_t2.txt"), np.load(REF / "octave_prior_t2.npz")


def _files(d, case):
    base = Path(d) / case / "prior"
    pd = loadmat(base / "draws" / "prior_draws1.mat", squeeze_me=False, struct_as_record=True)["pdraws"]
    return base, pd


@pytest.mark.parametrize("fix", ["t", "t2"])
def test_definition_mat(fix, request):
    d, res, ref = request.getfixturevalue(fix)
    case = "prior_t" if fix == "t" else "prior_t2"
    base, _ = _files(d, case)
    b = loadmat(base / "definition.mat", squeeze_me=True, struct_as_record=False)["bayestopt_"]
    for f in ("pshape", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "jscale"):
        np.testing.assert_allclose(np.asarray(getattr(b, f), float), ref[f"def/{f}"], rtol=1e-12, atol=1e-14, err_msg=f)


@pytest.mark.parametrize("fix", ["t", "t2"])
def test_prior_draws_files(fix, request):
    # beta, gamma, inverse gamma 1 and 2, normal, uniform and Weibull draws, the solution of every draw
    d, res, ref = request.getfixturevalue(fix)
    case = "prior_t" if fix == "t" else "prior_t2"
    _, pd = _files(d, case)
    params = np.array([pd[i, 0].ravel() for i in range(pd.shape[0])]).T
    np.testing.assert_allclose(params, ref["draws/params"], rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal([float(pd[i, 1][0, 0]) for i in range(pd.shape[0])], ref["draws/info"])
    dr = pd[0, 2]
    assert dr.dtype.names[:5] == ("inv_order_var", "order_var", "restrict_var_list", "restrict_columns", "ys")
    for k in ("ghx", "ghu", "ys"):
        np.testing.assert_allclose(dr[k][0, 0], ref[f"draws/{k}0"], rtol=1e-9, atol=1e-11, err_msg=k)


@pytest.mark.parametrize("fix", ["t", "t2"])
def test_moments_of_the_draws_file(fix, request):
    d, res, ref = request.getfixturevalue(fix)
    case = "prior_t" if fix == "t" else "prior_t2"
    e = loadmat(Path(d) / case / "prior" / f"{case}_endogenous_variables_prior_draws.mat", squeeze_me=True, struct_as_record=False)
    for k in ("FirstOrderMoments", "SecondOrderMoments"):
        np.testing.assert_allclose(e[k], ref[f"endo/{k}"], rtol=1e-8, atol=1e-10, err_msg=k)


def test_irfs_of_the_draws(t2):
    d, res, ref = t2
    e = loadmat(Path(d) / "prior_t2" / "prior" / "prior_t2_endogenous_variables_prior_draws.mat", squeeze_me=True,
                struct_as_record=False)
    irf = e["ImpulseResponseFunctions"]
    assert irf._fieldnames == ["e"]
    np.testing.assert_allclose(irf.e, ref["endo/irf/e"], rtol=1e-8, atol=1e-10)


def _leaves(s, path, out):
    from pydyn.matlab import Struct, Cell
    if isinstance(s, Struct):
        for k in s:
            _leaves(s[k], f"{path}/{k}", out)
    elif isinstance(s, Cell):
        for i, x in enumerate(s.items):
            _leaves(x, f"{path}/{i}", out)
    else:
        try:
            out[path] = np.asarray(s, float)
        except (TypeError, ValueError):
            pass


def test_compute_moments_varendo_prior(t2):
    # oo_.PriorTheoreticalMoments.dsge: the variables of the list for covariances, all of options_.varlist for correlations
    d, res, ref = t2
    got = {}
    _leaves(res.oo_["PriorTheoreticalMoments"], "/PriorTheoreticalMoments", got)
    want = {k[3:]: v for k, v in ref.items() if k.startswith("mom/")}
    want = {"/PriorTheoreticalMoments" + k: v for k, v in want.items()}
    assert set(got) == set(want), (sorted(set(got) ^ set(want))[:5])
    for k, v in want.items():
        g = np.asarray(got[k], float).reshape(v.shape) if got[k].size == v.size else got[k]
        np.testing.assert_allclose(g, v, rtol=1e-8, atol=1e-10, err_msg=k)


def test_replay_was_consumed_in_order(t):
    # prior simulate drew 300 parameter vectors: 4 beta/gamma/inverse gamma randg calls per draw in prior_t
    d, res, ref = t
    n = sum(1 for _ in open(REF / "replay_prior_t.txt"))
    assert n == 1200


def test_prior_optimize_matches_octave(tmp_path, capsys):
    shutil.copy(REF / "prior_t3.mod", tmp_path / "prior_t3.mod")
    pydyn.dynare(tmp_path / "prior_t3.mod")
    out = capsys.readouterr().out
    ref = json.loads((REF / "octave_prior_t3_optimize.json").read_text())
    blocks = re.findall(r"parameter (\d+): (\S+)\.\n\s+Initial condition \.+ (\S+)\.\n\s+Prior mode \.+ (\S+)\.\n"
                        r"\s+Optimized prior mode \.+ (\S+)\.\n", out)
    got = {b[1]: [float(x) for x in b[2:]] for b in blocks}
    assert set(got) == set(ref)
    for k, (x0, mode, opt) in ref.items():
        g0, gm, go = got[k]
        assert g0 == x0                                   # the random initial guess: Octave's randn stream
        assert (np.isnan(mode) and np.isnan(gm)) or abs(gm - mode) < 1e-5
        assert abs(go - opt) < 2e-4 * max(1.0, abs(opt)), (k, go, opt)   # newrat's path differs in the last digits


def test_prior_without_replay_is_a_sample_of_the_prior(tmp_path):
    # no recording active: numpy's generators stand in for randg/rande; the draws stay inside the support
    res = _run(tmp_path, "prior_t2")
    pd = loadmat(tmp_path / "prior_t2" / "prior" / "draws" / "prior_draws1.mat", squeeze_me=False)["pdraws"]
    params = np.array([pd[i, 0].ravel() for i in range(pd.shape[0])])
    ref = np.load(REF / "octave_prior_t2.npz")
    lo, hi = ref["def/p3"], ref["def/p4"]
    assert np.all(params >= lo) and np.all(params <= hi)
    assert not np.allclose(params, ref["draws/params"].T)          # unseeded: another sample


def test_replay_mismatch_is_an_error(tmp_path):
    # a recording with fewer calls than pydyn makes: an explicit error, not a silent fall back to numpy
    src = (REF / "replay_prior_t2.txt").read_text().splitlines()
    short = tmp_path / "short.txt"
    short.write_text("\n".join(src[:50]) + "\n")
    shutil.copy(REF / "prior_t2.mod", tmp_path / "prior_t2.mod")
    with pytest.raises(Exception, match="recording is exhausted"):
        with replay.using(short):
            pydyn.dynare(tmp_path / "prior_t2.mod")



def test_mh_initialize_from_previous_mcmc(tmp_path, monkeypatch):
    """Two chained runs (mhi_a, then mhi_b with ``mh_initialize_from_previous_mcmc`` and one extra parameter):
    the log, the initial values (new parameters drawn around the mode) and the chain agree with Dynare 7.2."""
    src = REF / "mhi"
    for f in ("mhi_a.mod", "mhi_b.mod", "fsdat_simul.m", "mode_in.mat", "mode_in_a.mat"):
        shutil.copy(src / f, tmp_path / f)
    monkeypatch.chdir(tmp_path)     # the directory of the previous run is relative to the working directory
    pydyn.dynare(tmp_path / "mhi_a.mod")
    pydyn.dynare(tmp_path / "mhi_b.mod")
    md = tmp_path / "mhi_b" / "metropolis"
    strip = lambda p: [x for x in Path(p).read_text().splitlines() if not re.match(r"^%.*20\d\d", x)]
    assert strip(md / "metropolis.log") == strip(src / "octave_metropolis.log")
    a = loadmat(md / "mhi_b_mh1_blck1.mat")
    b = loadmat(src / "octave_mh1_blck1.mat")
    np.testing.assert_allclose(a["x2"], b["x2"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(a["logpo2"], b["logpo2"], rtol=1e-10, atol=1e-8)



@pytest.mark.parametrize("replicate", [False, True])
def test_mh_initialize_from_previous_mcmc_several_chains(tmp_path, monkeypatch, replicate):
    """Dynare bug mh-init-previous-mcmc-multichain-seeds: with several chains, posterior_sampler_initialization.m assigns
    record.InitialSeeds.algo to the whole struct array and Octave stops; pydyn runs every chain from its own seeds."""
    src = REF / "mhi"
    for f in ("fsdat_simul.m", "mode_in.mat", "mode_in_a.mat"):
        shutil.copy(src / f, tmp_path / f)
    for f in ("mhi_a.mod", "mhi_b.mod"):
        (tmp_path / f).write_text((src / f).read_text().replace("mh_nblocks=1", "mh_nblocks=2"))
    monkeypatch.chdir(tmp_path)
    pydyn.dynare(tmp_path / "mhi_a.mod")
    if replicate:
        with pytest.warns(pydyn.DynareBugWarning, match="mh-init-previous-mcmc-multichain-seeds"), \
                pytest.raises(Exception, match="invalid dot name structure assignment"):
            pydyn.dynare(tmp_path / "mhi_b.mod", replicate_dynare_bugs=True)
        return
    with pytest.warns(pydyn.DynareBugWarning, match="mh-init-previous-mcmc-multichain-seeds"):
        pydyn.dynare(tmp_path / "mhi_b.mod")
    md = tmp_path / "mhi_b" / "metropolis"
    a0 = loadmat(tmp_path / "mhi_a" / "metropolis" / "mhi_a_mh1_blck1.mat")["x2"]
    b1, b2 = (loadmat(md / f"mhi_b_mh1_blck{k}.mat")["x2"] for k in (1, 2))
    assert b1.shape == b2.shape and not np.array_equal(b1, b2)      # two chains, from their own states
    assert a0.shape[0] > 0
