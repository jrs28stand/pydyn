"""pydyn.aim: Dynare 7.2's AIM solver (matlab/AIM/SP*.m, AIM_first_order_solver.m), checked against Octave 8.4.

tests/data/aim:
- <model>_AIM_octave.npz: the dynamic Jacobian g1 that Dynare hands to AIM_first_order_solver.m for tests/AIM/<model>_AIM.mod,
  and the dr.ghx, dr.ghu, dr.eigval it returns (Octave 8.4). fs2000x10L9_L goes through exact and numeric shifts and a
  107 x 107 eigensystem.
- nka.mod: a small NK model solved with dr=aim (-DCASE=1). AIM fails with aimcode 4 (CASE=2) or 3 (CASE=3); the solution has a
  root above qz_criterium (CASE=4).
- nke.mod: an estimation with aim_solver (csminwel; AIM fails at some of the points it tries). The reference comes from
  Dynare 7.2 with the aim-code-to-info bug corrected, since stock Dynare stops at the first failure.
"""
import io
import shutil
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import aim

DATA = Path(__file__).resolve().parent / "data" / "aim"


@pytest.mark.octave_exact
@pytest.mark.parametrize("name", ["ls2003_2L2L_AIM", "fs2000x10L9_L_AIM"])
def test_aim_on_dynares_jacobian(name):
    r = np.load(DATA / f"{name}_octave.npz")
    g1 = r["g1"]
    n = g1.shape[0]
    s = aim.first_order_solver(g1, n, int(r["nstatic"]), int(r["nspred"]), int(r["nsfwrd"]), r["order_var"] - 1, 1 + 1e-6,
                               echo=lambda *_: None)
    assert np.array_equal(s.ghx, r["ghx"])
    assert np.array_equal(s.ghu, r["ghu"])
    assert np.array_equal(s.eigval, r["eigval"])


def test_aim_default_path():
    r = np.load(DATA / "fs2000x10L9_L_AIM_octave.npz")
    g1 = r["g1"]
    s = aim.first_order_solver(g1, g1.shape[0], int(r["nstatic"]), int(r["nspred"]), int(r["nsfwrd"]), r["order_var"] - 1,
                               1 + 1e-6, echo=lambda *_: None)
    assert np.allclose(s.ghx, r["ghx"], rtol=0, atol=1e-11) and np.allclose(s.ghu, r["ghu"], rtol=0, atol=1e-11)
    # (not dr.eigval: the transition matrix has Jordan blocks, whose eigenvalues move by ~1e-3 for a 1e-12 change of ghx)
    assert s.eigval.shape == r["eigval"].shape


def _run(tmp_path, mod, *args, **kw):
    for f in DATA.glob("nk*"):
        shutil.copy(f, tmp_path)
    out = io.StringIO()
    with warnings.catch_warnings(), redirect_stdout(out):
        warnings.simplefilter("ignore")
        r = pydyn.dynare(tmp_path / mod, *args, **kw)
    return r, out.getvalue()


@pytest.mark.octave_exact
def test_stoch_simul_dr_aim(tmp_path):
    r, out = _run(tmp_path, "nka.mod", "-DCASE=1")
    ref = np.load(DATA / "nka_nke_octave.npz")
    dr = r.oo_["dr"]
    assert np.array_equal(np.asarray(dr["ghx"]), ref["nka_ghx"])
    assert np.array_equal(np.asarray(dr["ghu"]), ref["nka_ghu"])
    assert np.array_equal(np.ravel(dr["eigval"]), ref["nka_eigval"])
    assert sorted(dr.keys()) == sorted(["inv_order_var", "order_var", "ys", "ghx", "ghu", "eigval"])
    assert "   0.3581\n   0.5000\n" in out                 # AIM_first_order_solver.m: disp(dr.eigval)


@pytest.mark.parametrize("case,code,msg", [(2, 4, "Aim: too few explosive roots: indeterminacy"),
                                           (3, 3, "Aim: too many explosive roots: no stable equilibrium")])
def test_aim_failure(tmp_path, capsys, case, code, msg):
    """Dynare 7.2 (Octave 8.4): "Error in AIM: aimcode=<code> : ..." then "'aimCode' undefined" (replicate_dynare_bugs); with
    convertAimCodeToInfo given aimcode, info 10<code> and get_error_message's text."""
    for f in DATA.glob("nk*"):
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(pydyn.results.ResultsError) as e:
            pydyn.dynare(tmp_path / "nka.mod", f"-DCASE={case}")
        assert e.value.matlab_message == msg
        with pytest.raises(pydyn.results.ResultsError) as e:
            pydyn.dynare(tmp_path / "nka.mod", f"-DCASE={case}", replicate_dynare_bugs=True)
        assert e.value.matlab_message == "'aimCode' undefined"
    assert f"Error in AIM: aimcode={code} : {aim.aimerr(code)}" in capsys.readouterr().out
    with pytest.warns(pydyn.DynareBugWarning, match="aim-code-to-info"):
        with pytest.raises(pydyn.results.ResultsError):
            pydyn.dynare(tmp_path / "nka.mod", f"-DCASE={case}")


def test_aim_root_above_qz_criterium(tmp_path):
    """qz_criterium = 0.999 and a root of 0.9995: AIM solves (its own bound is 1+1e-6), the eigenvalue test gives info 3."""
    with pytest.raises(pydyn.results.ResultsError) as e:
        _run(tmp_path, "nka.mod", "-DCASE=4")
    assert e.value.matlab_message == "Blanchard & Kahn conditions are not satisfied: no stable equilibrium."


@pytest.mark.octave_exact
@pytest.mark.parametrize("case,fields", [(2, ["inv_order_var", "order_var", "ys"]),
                                         (4, ["inv_order_var", "order_var", "ys", "ghx", "ghu", "eigval"])])
def test_aim_failure_under_noprint(tmp_path, case, fields):
    """stoch_simul(noprint): oo_.dr as AIM_first_order_solver.m leaves it (Octave 8.4, aim-code-to-info corrected for case 2)."""
    for f in DATA.glob("nk*"):
        shutil.copy(f, tmp_path)
    text = (tmp_path / "nka.mod").read_text().replace("nomoments, nocorr);", "nomoments, nocorr, noprint);")
    (tmp_path / "nkn.mod").write_text(text)
    r, _ = _run(tmp_path, "nkn.mod", f"-DCASE={case}")
    assert list(r.oo_["dr"].keys()) == fields


@pytest.mark.octave_exact
def test_estimation_with_aim_solver(tmp_path):
    """csminwel from the prior mean: every likelihood evaluation solves with AIM; 476 of them fail (info 103, 104, 105) and are penalised
    as in Dynare with the aim-code-to-info bug corrected. Mode, log density and the decision rule at the mode are Octave's."""
    r, out = _run(tmp_path, "nke.mod")
    ref = np.load(DATA / "nka_nke_octave.npz")
    o = r.oo_
    assert float(np.ravel(o["likelihood_at_initial_parameters"])[0]) == float(ref["nke_lik0"])
    assert np.array_equal(np.ravel(o["posterior"]["optimization"]["mode"]), ref["nke_mode"])
    assert float(np.ravel(o["posterior"]["optimization"]["log_density"])[0]) == float(ref["nke_ld"])
    assert np.array_equal(np.asarray(o["dr"]["ghx"]), ref["nke_ghx"])
    assert np.array_equal(np.asarray(o["dr"]["ghu"]), ref["nke_ghu"])
    assert [out.count(f"Error in AIM: aimcode={c} ") for c in (3, 4, 5)] == [4, 455, 17]          # Octave's log
    with pytest.raises(pydyn.results.ResultsError) as e:
        _run(tmp_path, "nke.mod", replicate_dynare_bugs=True)
    assert e.value.matlab_message == "'aimCode' undefined"


def test_check_does_not_use_aim(tmp_path):
    """check.m runs resol with task 1, i.e. dyn_first_order_solver.m (QZ) even with options_.aim_solver: the four generalised
    eigenvalues, not AIM's two (Octave 8.4)."""
    for f in DATA.glob("nk*"):
        shutil.copy(f, tmp_path)
    text = (tmp_path / "nka.mod").read_text()
    text = text[:text.index("@#if CASE == 4\nstoch_simul")] + "options_.aim_solver = true;\ncheck;\n"
    (tmp_path / "nkc.mod").write_text(text)
    r, _ = _run(tmp_path, "nkc.mod", "-DCASE=1")
    assert np.size(r.oo_["dr"]["eigval"]) == 4


@pytest.mark.parametrize("mode", [0, -1, -2])
def test_identification_with_aim_solver(tmp_path, mode):
    """identification's compute_decision_rules calls (analysis.m, the finite-difference objective of
    get_perturbation_params_derivs) run AIM under options_.aim_solver; pydyn's do too (first_order), and the identification
    results are Octave's (nki_identif.mat of Dynare 7.2, Octave 8.4)."""
    from scipy.io import loadmat
    from test_identification import _cmp
    r, out = _run(tmp_path, "nki.mod", "-DCASE=1", f"-DMODE={mode}")
    assert "   0.3581\n   0.5000\n" in out                  # AIM_first_order_solver.m's disp(dr.eigval)
    ref = loadmat(DATA / f"ident{mode}" / "nki_identif.mat", struct_as_record=False)
    got = loadmat(tmp_path / "nki" / "identification" / "nki_identif.mat", struct_as_record=False)
    bad = []
    for k in ref:
        if k.startswith("__") or k == "store_options_ident" or k.startswith("STO_"):
            continue
        assert k in got, k
        _cmp(ref[k][0, 0], got[k][0, 0], k, bad, 1e-8)
    assert not bad, bad


def test_aim_with_varexo_det_stops_as_dynare(tmp_path):
    """stochastic_solvers.m reads dr.gx for the deterministic exogenous variables, which AIM does not set: Dynare 7.2 stops
    after AIM has solved (Octave 8.4)."""
    with pytest.raises(pydyn.results.ResultsError) as e:
        _run(tmp_path, "nkd.mod")
    assert e.value.matlab_message == "structure has no member 'gx'"


def test_aim_prints_under_noprint(tmp_path):
    """disp(dr.eigval) in AIM_first_order_solver.m does not look at noprint or verbosity."""
    for f in DATA.glob("nk*"):
        shutil.copy(f, tmp_path)
    text = (tmp_path / "nka.mod").read_text().replace("nomoments, nocorr);", "nomoments, nocorr, noprint);")
    (tmp_path / "nkn.mod").write_text(text)
    _, out = _run(tmp_path, "nkn.mod", "-DCASE=1")
    assert out == "   0.3581\n   0.5000\n"
