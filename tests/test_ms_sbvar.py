# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""The Markov-switching SBVAR toolbox (pydyn/ms_sbvar, docs/MS_SBVAR.md) against Dynare 7.2 under Octave 8.4.

tests/data/ms_sbvar/expected.npz holds, for the .mod files next to it, every k-th number of every file the toolbox wrote, the figures and the
pieces of the marginal data density (tests/ms_sbvar_compare.py makes it).  Tests that run Dynare's C programs are skipped without them."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import ResultsError
from pydyn import reflapack as rl
from pydyn.ms_sbvar import bugs, commands, numerics, programs, sbvar, setup
from pydyn.octave_rng import OctaveRandom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figcompare
import ms_sbvar_compare as C

needs_programs = pytest.mark.skipif(not programs.available(), reason="the MS-SBVAR programs are not built (msbvar/build.sh)")
needs_lapack = pytest.mark.skipif(not rl.available(), reason="the reference BLAS/LAPACK are not installed")
pytestmark = [pytest.mark.filterwarnings("ignore")]

VARS = "var Y Pie R; varobs Y Pie R;\n"
CHAIN = "markov_switching(chain=1,number_of_regimes=2,duration=3);\nsvar(variances, chain=1);\nset_dynare_seed(3);\noptions_.graph_save_formats.eps = 0;\n"
EST = ("ms_estimation(datafile=msdata,freq=4,initial_year=1959,final_year=1975,nlags=1,max_repeated_optimization_runs=0,max_number_of_stages=0,"
       "convergence_ending_value=1e-2);\n")
MODEL = VARS + "svar_identification; upper_cholesky; end;\n" + CHAIN


@pytest.fixture(scope="module")
def expected():
    with np.load(C.DATA / "expected.npz") as f:
        d = {k: f[k] for k in f.files}
    return d, json.loads(str(d.pop("texts")))


def write(folder, text, name="m"):
    for f in C.DATA.glob("*.m"):
        (folder / f.name).write_bytes(f.read_bytes())
    (folder / f"{name}.mod").write_text(text)
    return folder / f"{name}.mod"


def run(folder, text, name="m", **kw):
    return pydyn.dynare(write(folder, text, name), nosave=True, **{"nograph": True, **kw})


def close(a, b, tol):
    return a.shape == b.shape and np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True)


# ================================================================================================ against Octave
def check_case(tmp_path, expected, case, exact, tol):
    d, texts = expected
    r = run(tmp_path, (C.DATA / f"{case}.mod").read_text(), case, octave_exact=exact, replicate_dynare_bugs=exact, nograph=False)
    mine = C.files(tmp_path)
    for k, v in d.items():
        name, _, file = k.partition("|")
        if name == case and file != "figures" and not file.startswith("mardd|"):
            assert file in mine, file
            assert close(mine[file], v, tol), file
    assert set(mine) == {k.partition("|")[2] for k in d if k.startswith(case + "|") and not k.endswith("|figures") and "|mardd|" not in k}
    t, v = C.figures(figcompare.mine(r))
    assert t == texts[case]
    assert np.allclose(v, d[f"{case}|figures"], rtol=max(tol, 1e-12))
    assert [f.saved + ".eps" for f in r.gfx.figures if f.saved] == texts[case + "|saved"]
    return r


@needs_programs
@pytest.mark.parametrize("case", ["ms_chains", "ms_tags", "ms_reduced", "ms_simszha"])
def test_commands_as_octave(tmp_path, expected, case):
    """Every file and figure of runs that use every option of the commands (files hold six digits: another compiler may differ in the last)."""
    r = check_case(tmp_path, expected, case, True, 1e-5)
    assert sorted(r.oo_["ms"]) == ["A0", "Aplus", "Q", "Zeta"]


@needs_programs
def test_default_mode_as_octave(tmp_path, expected):
    check_case(tmp_path, expected, "ms_simszha", False, 1e-5)


@needs_lapack
@pytest.mark.parametrize("case", ["sb_dynare", "sb_exclusions", "sb_reduced"])
@pytest.mark.parametrize("exact", [True, False])
def test_sbvar_as_octave(tmp_path, expected, case, exact):
    r = check_case(tmp_path, expected, case, exact, 0.0)
    for k, v in expected[0].items():
        if k.startswith(f"{case}|mardd|"):
            a = np.array(r.sbvar_result[k.split("|")[2]], float)
            if k.endswith("yafyrghate"):
                a[:, 2:] /= 100                                  # msstart2.m has divided it for its figure
            assert np.array_equal(C.sample(a), v), k


# ================================================================================================ numbers
def _estimate(exact, nvar=3):
    from pydyn.estimation import load_data
    z = load_data(str(C.DATA / "msdata.m"), ["Y", "Pie", "R"][:nvar], None)[:188]
    with rl.octave_exact(exact):
        rng = OctaveRandom(0)
        return numerics.estimate(z, 2, 4, [1, 1, .1, 1.2, 1, 1], lambda: numerics.cholesky(nvar, 2, False, True), True, False, rng), rng


def test_numpy_path_agrees():
    """Without the reference LAPACK: the same mode to the optimiser's tolerance, the same density."""
    out = []
    for exact in (True, False) if rl.available() else (False,):
        e, rng = _estimate(exact)
        with rl.octave_exact(exact):
            out.append((e, sbvar.log_mdd(e, rng, 50, 200)))
    a, b = out[0], out[-1]
    assert np.allclose(np.abs(a[0].A0), np.abs(b[0].A0), atol=1e-4)
    assert abs(a[1].vlogY - b[1].vlogY) < 1e-6


@needs_lapack
@pytest.mark.parametrize("nvar", [1, 2, 3])
def test_kernel_is_the_python_code(monkeypatch, nvar):
    from pydyn import _ckernel
    if _ckernel.lib() is None:
        pytest.skip("no compiled kernels")
    e, rng = _estimate(True, nvar)
    state = rng.get_state()
    with rl.octave_exact():
        fast = sbvar.log_mdd(e, OctaveRandom(0, *state), 30, 60)
        real = _ckernel.ms_gibbs

        def partly(lap, k, fss, q, UT, Tinv, b, A0, iters, skip, normals, uniforms, out, const):
            """A kernel that gives up on the way: Python goes on with the numbers already drawn."""
            m = min(iters, 20)
            return real(lap, k, fss, q, UT, Tinv, b, A0, m, min(skip, m), normals, uniforms, out, const)
        monkeypatch.setattr(_ckernel, "ms_gibbs", partly)
        mixed = sbvar.log_mdd(e, OctaveRandom(0, *state), 30, 60)
        monkeypatch.setattr(_ckernel, "ms_gibbs", lambda *a: None)
        slow = sbvar.log_mdd(e, OctaveRandom(0, *state), 30, 60)
    assert np.array_equal(fast.vlog_a0_Yao, slow.vlog_a0_Yao) and fast.vlogY == slow.vlogY
    assert np.array_equal(mixed.vlog_a0_Yao, slow.vlog_a0_Yao)


def test_density_integrates_the_gibbs_kernel():
    """Chib's identity against a formula: with one variable the posterior of a0 is a gamma in a0^2, so p(Y) is known in closed form."""
    import math
    e, rng = _estimate(rl.available(), 1)
    d, p = e.data, e.post
    with rl.octave_exact(rl.available()):
        got = sbvar.log_mdd(e, rng, 10, 10).vlogY
    H0, Hp = e.Hp, e.H0
    s0 = float(np.linalg.inv(e.H0)[0, 0])
    T, k = d.fss, d.ncoef
    # integrate out A+ (normal) and a0: int |a|^T exp(-S a^2 / 2) da with S = H0inv
    S = float(p.H0inv[0][0, 0])
    det = lambda M: np.linalg.slogdet(M)[1]
    exact = (-0.5 * T * math.log(2 * math.pi) + 0.5 * math.log(s0) - 0.5 * math.log(2 * math.pi) + 0.5 * det(p.Hpinvt[0]) - 0.5 * det(p.Hpinv[0])
             + math.lgamma((T + 1) / 2) - 0.5 * (T + 1) * math.log(S / 2))
    # H0invt (the prior of a0 given that A+ is centred on a0) is inv(H0): the random walk mean is integrated out
    assert np.allclose(p.H0invt[0], s0)
    assert H0.shape == (k, k) and Hp.shape == (1, 1)
    assert abs(got - exact) < 1e-8


@needs_lapack
def test_inverse_of_a_lower_triangular_matrix():
    """Octave's inv uses dtrtri with 'L' there, not LU, which differs in the last bit here: num2hex(inv(A)) of Octave 8.4."""
    from pydyn import octave_la
    A = np.array([[0.63, 0, 0], [0.52, -2.68, 0], [6.52, 4.74, -3.52]])
    octave = ("0x1.9659659659659p+0 0x1.3b6020fe3dbd9p-2 0x1.ad6b85177e46ep+1 0x0p+0 -0x1.7e16ece540f48p-2 -0x1.0142583a5b01cp-1 0x0p+0 0x0p+0 "
              "-0x1.22e8ba2e8ba2fp-2")
    want = np.array([float.fromhex(v) for v in octave.split()])
    assert np.array_equal(rl.inv(A).ravel(order="F"), want)
    assert not np.array_equal(octave_la.inv(A).ravel(order="F"), want)


def test_markov_file():
    text = setup.markov_file([setup.Chain([2.5, 2.5], [], "ALL"), setup.Chain([4, 4, 4], [1, 2], [])], 3, 2)
    assert "//== Dirichlet dimensions for state_variable[2] ==//\n2 2 2 \n" in text
    assert text.endswith("coefficients ==//\n0 1 \n0 1 \n0 0 \n\n//== Controlling states variables for variance ==//\n1 0 \n1 0 \n1 0 \n")
    c = setup.Chain([4, 4, 4], [1], [])
    c.restrict([[1, 3, 0], [3, 3, 1]])
    text = setup.markov_file([c], 1, 1)
    assert "//== Dirichlet dimensions for state_variable[1] ==//\n2 3 1 \n" in text
    with pytest.raises(Exception, match="only at 0 or 1"):
        c.restrict([[1, 2, 0.3]])


def test_log_densities():
    text = "Muller log(mdd) = 1.840571e+03\nBridge log(mdd) = 1.8e+03\n"
    assert commands.log_densities(text) == commands.log_densities(text, True) == (1840.571, 1800.0)
    text = "Muller log(mdd) = -7.159977e+02\nBridge log(mdd) = -7.172817e-02\n"
    assert commands.log_densities(text, True) == (-1.0, -1.0)
    assert commands.log_densities(text) == (-715.9977, -0.07172817)


# ================================================================================================ use
@needs_programs
def test_matlab_lines_python_calls_and_flat_file(tmp_path):
    r = run(tmp_path, MODEL + EST + "[options_, oo_] = ms_simulation(M_, options_, oo_);\n".replace("[", "options_ = initialize_ms_sbvar_options(M_, "
            "options_);\noptions_.ms.mh_replic = 250;\noptions_.ms.drop = 20;\noptions_.ms.adaptive_mh_draws = 200;\n[") +
            "[Q, A0, Aplus, Zeta] = load_flat_file(M_.fname);\nx = size(oo_.ms.A0);\n")
    ms = r.oo_["ms"]
    assert np.allclose(r.vars["A0"], ms["A0"], atol=1e-6) and np.allclose(r.vars["Q"], ms["Q"], atol=1e-6)
    assert np.allclose(commands.load_flat_file("m", tmp_path)["Zeta"], ms["Zeta"], atol=1e-6)
    assert len((tmp_path / "simulation_m.out").read_text().splitlines()) == 250
    r.ms_command("ms_forecast", horizon=3, shock_draws=20, error_band_percentiles=[0.2, 0.8])
    a = np.loadtxt(tmp_path / "m/Forecast/forecasts_percentiles_m.out")
    assert a.shape == (6, 3)
    first = (tmp_path / "simulation_m.out").read_bytes()
    r.ms_command("ms_simulation", mh_replic=250, drop=20, adaptive_mh_draws=200)
    assert (tmp_path / "simulation_m.out").read_bytes() == first                                  # set_dynare_seed fixes the draws


def test_nothing_is_loaded_without_need(tmp_path):
    code = "import sys, pydyn; assert not any(m.startswith('pydyn.ms_sbvar') for m in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(pydyn.__file__).parents[1])


@needs_lapack
def test_sbvar_needs_no_programs(tmp_path, monkeypatch):
    monkeypatch.setattr(programs, "find", lambda name: (_ for _ in ()).throw(programs.ProgramError("none")))
    r = run(tmp_path, VARS + "svar_identification; lower_cholesky; end;\n")
    assert r.sbvar(datafile="msdata", freq=4, initial_year=1959, nlags=1)["vlogY"] > 0


def test_missing_programs(tmp_path, monkeypatch):
    real = Path.is_file
    monkeypatch.setenv("PYDYN_MSBVAR_DIR", str(tmp_path / "none"))
    monkeypatch.setattr(Path, "is_file", lambda p: False if p.name.startswith("ms_sbvar_") else real(p))
    with pytest.raises(ResultsError, match=r"msbvar/build.sh <Dynare 7.2 source tree>"):
        run(tmp_path, MODEL + EST)
    assert not list(tmp_path.glob("*.prn"))


def _fake(tmp_path, monkeypatch, body):
    d = tmp_path / "bin"
    d.mkdir()
    for n in (programs.INIT, programs.COMMAND):
        (d / n).write_text("#!/bin/sh\n" + body)
        (d / n).chmod(0o755)
    monkeypatch.setenv("PYDYN_MSBVAR_DIR", str(d))


@pytest.mark.parametrize("body, message", [("echo 'something is wrong'; exit 70", "stopped with an error:\n  something is wrong"),
                                           ("kill -SEGV $$", "stopped by signal 11"), ("exit 0", "wrote no initialization file")])
def test_a_failing_program_is_an_error_and_leaves_the_folder(tmp_path, monkeypatch, body, message):
    _fake(tmp_path, monkeypatch, body)
    m = tmp_path / "work"
    m.mkdir()
    with pytest.raises(ResultsError, match=re.escape(message)):
        run(m, MODEL + EST)
    assert not list(m.glob("*.prn")) + list(m.glob("*.dat")) + list(m.glob("*.out"))


@needs_programs
def test_files_of_others_are_kept(tmp_path):
    (tmp_path / "m.mat").write_text("mine")
    with pytest.raises(ResultsError, match="m.mat exists and was not written by pydyn"):
        run(tmp_path, MODEL + EST)
    assert (tmp_path / "m.mat").read_text() == "mine"


# ================================================================================================ errors
@needs_programs
@pytest.mark.parametrize("tail, message", [
    (EST.replace(",nlags=1", ",nlags=1,no_bayesian_prior"), "'H0multi' undefined"),
    (EST.replace(",nlags=1", ",nlags=1,cross_restrictions"), "cross_restrictions: Dynare 7.2 stops"),
    (EST.replace(",nlags=1", ",nlags=1,coefficients_prior_hyperparameters=[1 2 3]"), "vector of 6 numbers"),
    (EST.replace("final_year=1975", "final_year=2050"), "out of bound"),
    (EST.replace("freq=4", "freq=1"), "monthly or quarterly"),
    ("ms_estimation(no_create_init);\n", "without no_create_init"),
    ("ms_simulation;\n", "Could not find free parameter file: est_free_m.out"),
    ("ms_irf;\n", "Could not find free parameter file"),
    (EST + "ms_compute_mdd;\n", "Could not find Metropolis Hastings file: simulation_m.out"),
    (EST + "ms_irf(regime=3);\n", "there are 2 regimes"),
    (EST + "ms_irf(error_band_percentiles=[0.5 1]);\n", "between 0 and 1"),
    (EST + "ms_irf(free_parameters=[1 2]);\n", "no code of Dynare 7.2 reads it"),
    (EST + "ms_irf(shock_draws=20,horizon=2) Y;\n", "'var_list' undefined"),
    (EST + "ms_forecast(file_tag='a b');\n", "cannot be a tag"),
])
def test_errors(tmp_path, tail, message):
    with pytest.raises(ResultsError, match=re.escape(message)):
        run(tmp_path, MODEL + tail)


@pytest.mark.parametrize("options, message", [
    ("cms=1", "Dynare 7.2 stops with an error"), ("ncsk=1", "Dynare 7.2 stops"), ("dummy_obs=4", "Dynare 7.2 stops"),
    ("real_pseudo_forecast=1", "Dynare 7.2 stops"), ("cross_restrictions", "Dynare 7.2 stops"), ("indxestima=0", "IxEstima=1"),
    ("no_bayesian_prior", "'H0invtld' undefined"), ("vlistlog=(m)", ""),
])
def test_sbvar_errors(tmp_path, options, message):
    with pytest.raises((ResultsError, RuntimeError), match=re.escape(message)):
        run(tmp_path, VARS + "svar_identification; lower_cholesky; end;\n" + f"sbvar(datafile=msdata,freq=4,initial_year=1959,nlags=1,{options});\n")


def test_without_effect_as_in_dynare(tmp_path):
    with pytest.warns(Warning, match=r"sbvar\(ms.nstd\): the option has no effect in Dynare 7.2"):
        run(tmp_path, VARS + "svar_identification; lower_cholesky; end;\nsbvar(datafile=msdata,freq=4,initial_year=1959,nlags=1,nstd=5,eq_ms=2);\n")


def test_duration_vector(tmp_path):
    """The preprocessor of Dynare 7.2 aborts on duration = [vector]; the message says how to go on."""
    with pytest.raises(RuntimeError, match=r"ms_chain\(1\).regime\(2\).duration = 4"):
        run(tmp_path, VARS + "markov_switching(chain=1,number_of_regimes=2,duration=[2.5, 4]);\n")


def test_restrictions_of_markov_switching_in_options(tmp_path):
    """The preprocessor's JSON of this statement is not JSON; the statement leaves what the driver leaves."""
    r = run(tmp_path, "var y; varexo e; model; y = 0.5*y(-1) + e; end;\nmarkov_switching(chain=1,number_of_regimes=3,duration=2.5,"
            "restrictions=[[1,3,0],[3,1,0.25]]);\nsvar(coefficients, equations=[1,2], chain=1);\nc = options_.ms.ms_chain(1).restrictions{2};\n"
            "n = numel(options_.ms.ms_chain(1).regime);\nq = options_.ms.ms_chain(1).svar_coefficients.equations;\n")
    assert np.ravel(r.vars["c"]).tolist() == [3, 1, 0.25] and float(r.vars["n"]) == 3 and np.shape(r.vars["q"]) == (2, 1)


# ================================================================================================ places where Dynare looks wrong
@pytest.fixture
def corrected(monkeypatch):
    monkeypatch.setattr(bugs, "AS_DYNARE", set())


def _a0(folder, var, block, **kw):
    folder.mkdir()
    r = run(folder, f"var {var}; varobs Y Pie R;\nsvar_identification;\n{block}\nend;\n", **kw)
    return r.sbvar(datafile="msdata", freq=4, initial_year=1959, nlags=1)["A0hat"]


BLOCK = "exclusion lag 0; equation 1, Pie, Y; equation 2, Y;"


@needs_lapack
def test_restrictions_follow_the_names(tmp_path, monkeypatch):
    """Equation 1 leaves out Pie and Y (rows 2 and 1 of the data); Dynare leaves out Pie and R when the var statement has another order."""
    d = _a0(tmp_path / "a", "R Pie Y", BLOCK)
    assert (np.abs(d[:, 0]) > 1e-12).tolist() == [True, False, False]
    same = _a0(tmp_path / "b", "Y Pie R", BLOCK)
    monkeypatch.setattr(bugs, "AS_DYNARE", set())
    good = _a0(tmp_path / "c", "R Pie Y", BLOCK)
    assert (np.abs(good[:, 0]) > 1e-12).tolist() == [False, False, True]
    assert np.array_equal(good, same)                                                             # what Dynare gives in the order of the data
    lag = "exclusion lag 0; equation 1, Pie, Y; equation 2, Y; exclusion lag 1; equation 3, R;"
    assert np.array_equal(_a0(tmp_path / "d", "R Pie Y", lag), _a0(tmp_path / "e", "Y Pie R", lag))
    assert (np.abs(_a0(tmp_path / "f", "R Pie Y", BLOCK, replicate_dynare_bugs=True)[:, 0]) > 1e-12).tolist() == [True, False, False]


@needs_programs
def test_labels_follow_the_data(tmp_path, monkeypatch):
    m = MODEL.replace("var Y Pie R;", "var R Pie Y;", 1) + EST + "ms_irf(shock_draws=20,horizon=2,median);\n"
    with pytest.warns(Warning, match="the names are wrong"):
        r = run(tmp_path, m, nograph=False)
    assert [c[1][0] for c in r.gfx.figures[0].calls if c[0] == "title"] == ["R shock from R", "Pie shock from R", "Y shock from R"]
    monkeypatch.setattr(bugs, "AS_DYNARE", set())
    r = run(tmp_path, m, nograph=False)
    assert [c[1][0] for c in r.gfx.figures[0].calls if c[0] == "title"] == ["Y shock from Y", "Pie shock from Y", "R shock from Y"]


@needs_programs
def test_mdd_corrections(tmp_path, monkeypatch):
    """Data times 100: the log density is negative (Dynare: -1); it and maxparams stay in oo_.ms; the output tag; the mean as centre."""
    sim = EST.replace("msdata", "ms100") + "ms_simulation(mh_replic=250,adaptive_mh_draws=300);\n"
    mdd = "ms_compute_mdd(proposal_draws=500);\n"
    (tmp_path / "a").mkdir()
    r = run(tmp_path / "a", MODEL + sim + mdd)
    assert float(r.oo_["ms"]["mueller_log_mdd"]) == -1 and "maxparams" not in r.oo_["ms"]
    file = commands.log_densities((tmp_path / "a/mdd_t3_m.out").read_text())
    assert file[0] < -100 and file[1] < -100
    r.ms_command("ms_compute_mdd", proposal_draws=500, use_mean_center=True)
    assert commands.log_densities((tmp_path / "a/mdd_t3_m.out").read_text()) == file              # Dynare: the option changes nothing
    r.ms_command("ms_compute_mdd", proposal_draws=500, output_file_tag="new")
    assert not (tmp_path / "a/mdd_t3_new.out").exists() and "mueller_log_mdd" not in r.oo_["ms"]
    monkeypatch.setattr(bugs, "AS_DYNARE", set())
    r.ms_command("ms_compute_mdd", proposal_draws=500, output_file_tag="new")
    assert commands.log_densities((tmp_path / "a/mdd_t3_new.out").read_text()) == file
    assert (float(r.oo_["ms"]["mueller_log_mdd"]), float(r.oo_["ms"]["bridged_log_mdd"])) == file
    r.ms_command("ms_compute_probabilities")
    assert float(r.oo_["ms"]["mueller_log_mdd"]) == file[0] and np.size(r.oo_["ms"]["maxparams"]) > 10
    r.ms_command("ms_compute_mdd", proposal_draws=500, use_mean_center=True)
    mean = float(r.oo_["ms"]["mueller_log_mdd"])
    assert mean != file[0] and abs(mean - file[0]) < 20


@needs_programs
def test_simulation_tag(tmp_path, monkeypatch):
    sims = "ms_simulation(mh_replic=40,adaptive_mh_draws=200);\nms_simulation(mh_replic=15,adaptive_mh_draws=200,output_file_tag=few);\n"
    r = run(tmp_path, MODEL + EST + sims)

    def irf(**kw):
        r.ms_command("ms_irf", horizon=2, parameter_uncertainty=True, median=1, **kw)
        return (tmp_path / "m/IRF/ir_percentiles_ergodic_m.out").read_text()
    plain = irf()
    assert irf(simulation_file_tag="few") == plain                                                # as Dynare
    monkeypatch.setattr(bugs, "AS_DYNARE", set())
    few = irf(simulation_file_tag="few")
    assert few != plain
    (tmp_path / "simulation_m.out").write_bytes((tmp_path / "simulation_few.out").read_bytes())
    assert irf() == few


@needs_programs
def test_forecast_after_data(tmp_path, monkeypatch):
    r = run(tmp_path, MODEL + EST)
    f = tmp_path / "m/Forecast"
    from scipy.io import loadmat

    def fc():
        r.ms_command("ms_forecast", horizon=3, data_obs_nbr=2, shock_draws=100)
        return np.loadtxt(f / "forecasts_percentiles_m.out"), loadmat(f / "forecast.mat")["forecast_data"]
    a, d = fc()
    assert a.shape == (15, 3) and np.array_equal(d[1], a[3:6])                                     # as Dynare: rows of two percentiles mixed
    monkeypatch.setattr(bugs, "AS_DYNARE", set())
    a, d = fc()
    assert d.shape == (3, 5, 3) and np.array_equal(d[1], a[5:10])
    assert np.array_equal(d[0, :2], d[2, :2]) and np.all(d[0, 2:] <= d[2, 2:])                    # the data, then ordered percentiles


@needs_programs
def test_other_corrections(tmp_path, monkeypatch, corrected):
    r = run(tmp_path, MODEL.replace("svar(", "options_.TeX = 1;\nsvar(") + EST +
            "ms_irf(shock_draws=20,horizon=2) Y;\nms_forecast(shock_draws=20,horizon=2,regimes);\nsvar_global_identification_check;\n", nograph=False)
    assert [c[1][0] for c in r.gfx.figures[0].calls if c[0] == "title"] == ["Y shock from Y"]
    out = tmp_path / "m/Output/Forecast"
    assert sorted(p.name for p in out.glob("*.tex")) == ["MS-forecast-1-regime-1.tex", "MS-forecast-1-regime-2.tex"]
    assert (out / "MS-forecast-1-regime-1.tex").read_text().startswith("\\begin{figure}\n")


@needs_programs
def test_transition_restrictions(tmp_path, corrected):
    text = VARS + "svar_identification; upper_cholesky; end;\nmarkov_switching(chain=1,number_of_regimes=3,duration=3,restrictions=[[1,2,0]]);\n" \
        + CHAIN.split("\n", 1)[1] + EST
    Q = np.asarray(run(tmp_path, text).oo_["ms"]["Q"])
    assert Q[1, 0] == 0 and Q[2, 0] > 0 and np.allclose(Q.sum(axis=0), 1) and Q[0, 2] != 0


@needs_programs
def test_seed_zero(tmp_path, monkeypatch):
    text = (MODEL + EST).replace("set_dynare_seed(3);\n", "")
    seeds = []
    real = programs.run
    monkeypatch.setattr(programs, "run", lambda name, words, *a: (seeds.append(words[words.index("-seed") + 1]) if "-seed" in words else None,
                                                                 real(name, words, *a))[1])
    with pytest.warns(Warning, match="take a random one"):
        r = run(tmp_path, text)
    monkeypatch.setattr(bugs, "AS_DYNARE", set())
    r.ms_command("ms_forecast", horizon=2, shock_draws=10)
    assert seeds == ["0", "5489"]


@needs_lapack
def test_check_and_figure_switch(tmp_path, monkeypatch, capsys):
    text = VARS + "svar_identification; lower_cholesky; end;\n"
    with pytest.raises(ResultsError, match="cannot be indexed with {"):
        run(tmp_path, text + "svar_global_identification_check;\n")
    sb = "sbvar(datafile=msdata,freq=4,initial_year=1959,nlags=1,indxgforehat=0);\n"
    assert len(run(tmp_path, text + sb, nograph=False).gfx.figures) == 5
    monkeypatch.setattr(bugs, "AS_DYNARE", set())
    r = run(tmp_path, text + "svar_global_identification_check;\n" + sb, nograph=False)
    assert "always identified" in capsys.readouterr().out and len(r.gfx.figures) == 4


def test_every_key_is_in_the_guide():
    guide = (Path(__file__).resolve().parents[1] / "docs/MS_SBVAR.md").read_text()
    assert all(f"`{k}`" in guide for k in bugs.AS_DYNARE)
