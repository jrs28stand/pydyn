# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""stoch_simul(partial_information) against Dynare 7.2 under Octave 8.4, and against models whose solution is known.

tests/data/partial_info holds the .mod files and expected.npz with Dynare's oo_ (dr, irfs, autocorr, contemporaneous_correlation).
``python tests/test_partial_info.py FOLDER`` rebuilds expected.npz from FOLDER/<case>.mat (oo_ of Dynare runs)."""
import contextlib
import io
import re
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

DATA = Path(__file__).resolve().parent / "data" / "partial_info"
CASES = sorted(p.stem for p in DATA.glob("*.mod"))
KEEP = ("dr", "irfs", "autocorr", "contemporaneous_correlation", "steady_state", "keep")
pytestmark = pytest.mark.filterwarnings("ignore")


def flat(x, name, out):
    """Numeric leaves of a structure read by loadmat."""
    if isinstance(x, np.ndarray) and x.dtype.names:
        for k in x.dtype.names:
            flat(x[k][0, 0], f"{name}.{k}", out)
    elif isinstance(x, np.ndarray) and x.dtype == object:
        for i, v in enumerate(x.ravel(order="F")):
            flat(v, f"{name}{{{i + 1}}}", out)
    elif isinstance(x, np.ndarray) and x.dtype.kind in "fcbiu":
        out[name] = x.astype(complex if x.dtype.kind == "c" else float)
    return out


def collect(path):
    oo = loadmat(path)["oo_"]
    out = {}
    for k in KEEP:
        if k in oo.dtype.names:
            flat(oo[k][0, 0], k, out)
    return out


def run(name, tmp_path, text=None, **kw):
    import pydyn
    mod = tmp_path / f"{name}.mod"
    if text is None:
        shutil.copy(DATA / f"{name}.mod", mod)
    else:
        mod.write_text(text)
    with contextlib.redirect_stdout(io.StringIO()):
        return pydyn.dynare(mod, **kw)


def result(res, tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import accept_pydyn
    accept_pydyn.write_mat(res, tmp_path / "zz.mat")
    return collect(tmp_path / "zz.mat")


def source(name="hand", **change):
    text = (DATA / f"{name}.mod").read_text()
    for a, b in change.items():
        text = text.replace({"cmd": "contemporaneous_correlation,nograph", "obs": "varobs s w;", "shk": "var e; stderr 1;", "e": "stderr 1;",
                             "n": "stderr 0.7;", "v": "stderr 0.4;", "pre": "varobs"}[a], b)
    return text


@pytest.fixture(scope="module")
def expected():
    z = np.load(DATA / "expected.npz")
    out = {}
    for k in z.files:
        case, name = k.split("|")
        out.setdefault(case, {})[name] = z[k]
    return out


@pytest.mark.parametrize("name", CASES)
def test_octave_mode_is_bit_identical(name, tmp_path, expected):
    from pydyn import reflapack
    if not reflapack.available():
        pytest.skip("no reference LAPACK")
    got = result(run(name, tmp_path, octave_exact=True, replicate_dynare_bugs=True), tmp_path)
    want = expected[name]
    assert set(got) == set(want)
    bad = [k for k in want if not np.array_equal(got[k], want[k], equal_nan=True)]
    if name == "osrpi":                                       # (the parameters come from an optimiser: compared with Octave elsewhere)
        bad = [k for k in bad if not np.allclose(got[k], want[k], rtol=1e-9)]
    assert not bad


@pytest.mark.parametrize("name", [c for c in CASES if c not in ("osrpi", "unstablenp")])
def test_default_mode(name, tmp_path, expected):
    from pydyn import reflapack
    got = result(run(name, tmp_path), tmp_path)
    for k, w in expected[name].items():
        if k.startswith(("dr.", "keep.")) and not k.endswith((".ys", "rank", "PI_FL_RANK", "PI_eu")):
            if k.endswith(("eigval", "PI_gev")) or not reflapack.available():
                continue                                      # order, complex phase, or (without the reference LAPACK) basis of the state differ
            if name == "ramseyq":
                continue                                      # (C2 has the condition number 1e7)
        assert got[k].shape == w.shape and np.allclose(got[k], w, rtol=1e-6, atol=1e-8 * max(1.0, np.max(np.abs(w), initial=0, where=np.isfinite(w))), equal_nan=True), k


# ------------------------------------------------------------------------------------------ against solutions known otherwise
def by_hand(se, sn, sv, T=8):
    """y = b*E_t y(+1) + z + k*w when agents see s = z + n and w: E_t z(+j) from the scalar Kalman filter."""
    b, r, rw, k = .9, .8, .5, .3
    P = se ** 2
    for _ in range(2000):
        K = P / (P + sn ** 2)
        P = r * r * P * (1 - K) + se ** 2
    K = P / (P + sn ** 2)
    out = {}
    for name, size in (("e", se), ("n", sn), ("v", sv)):
        z = zz = w = 0.0
        path = []
        for t in range(T):
            hit = size if t == 0 else 0.0
            z = r * z + (hit if name == "e" else 0.0)
            w = rw * w + (hit if name == "v" else 0.0)
            zz = r * zz + K * (z + (hit if name == "n" else 0.0) - r * zz)
            path.append(z + k * w + b * (r * zz / (1 - b * r) + k * rw * w / (1 - b * rw)))
        out[f"y_{name}"] = np.array(path)
    return out


def irfs(res):
    from pydyn.matlab import farr
    return {k: farr(v).ravel() for k, v in res.oo_["irfs"].items()}


def test_the_solution_by_hand(tmp_path):
    got = irfs(run("hand", tmp_path))
    for k, w in by_hand(1, .7, .4).items():
        assert np.max(np.abs(got[k] - w)) < 5e-6 * np.max(np.abs(w))               # Dynare's added measurement error of 1e-6


def off(result, truth):
    return max(np.max(np.abs(result[k] - w)) / np.max(np.abs(w)) for k, w in truth.items())


def test_added_measurement_error(tmp_path, monkeypatch):
    """Shocks a thousand times smaller must give responses a thousand times smaller: Dynare's are 20 to 40% off, the corrected ones not."""
    from pydyn import results_pinfo as rp
    want = by_hand(1e-3, .7e-3, .4e-3)
    assert off(irfs(run("scaled", tmp_path)), want) > 0.3
    monkeypatch.setattr(rp, "AS_DYNARE", rp.AS_DYNARE - {"added_measurement_error"})
    assert off(irfs(run("scaled", tmp_path)), want) < 1e-8
    assert off(irfs(run("scaled", tmp_path, replicate_dynare_bugs=True)), want) > 0.3


def full_and_ordinary(tmp_path, text):
    """The same file with everything observed and without partial_information."""
    from pydyn.matlab import farr
    out = []
    for i, t in enumerate((text, text.replace("partial_information,", ""))):
        r = run(f"case{len(list(tmp_path.glob('*.mod')))}{i}", tmp_path, t)
        out.append((irfs(r), farr(r.oo_["contemporaneous_correlation"]), farr(r.oo_["autocorr"].items[2])))
    return out


@pytest.mark.parametrize("name,key", [("novarobs", None), ("corrsh", "responses_correlated_shocks"), ("rbclog", "loglinear_not_applied"),
                                      ("leads", None), ("sing", None), ("unit", "unit_roots_finite_moments")])
def test_everything_observed_is_the_ordinary_solution(name, key, tmp_path, monkeypatch):
    from pydyn import results_pinfo as rp
    text = re.sub(r"varobs [^;]*;", "", (DATA / f"{name}.mod").read_text())
    if key:
        (a, _, _), (b, _, _) = full_and_ordinary(tmp_path, text)
        differs = off(a, {k: v for k, v in b.items() if np.max(np.abs(v)) > 1e-10})
        assert differs > 0.01 or key == "unit_roots_finite_moments"
        monkeypatch.setattr(rp, "AS_DYNARE", rp.AS_DYNARE - {key, "added_measurement_error"})
    (a, ca, aa), (b, cb, ab) = full_and_ordinary(tmp_path, text)
    assert off(a, {k: v for k, v in b.items() if np.max(np.abs(v)) > 1e-10}) < 1e-5
    assert np.allclose(ca, cb, atol=1e-5, equal_nan=True) and np.allclose(aa, ab, atol=1e-5, equal_nan=True)


def test_measurement_errors(tmp_path, monkeypatch):
    """Dynare stops with two observed variables; corrected, a measurement error of s is the same as a larger shock n."""
    from pydyn import results_pinfo as rp
    from pydyn.results import ResultsError
    both = source(shk="var e; stderr 1; var s; stderr 0.3; var w; stderr 0.2;")
    with pytest.raises(ResultsError, match="nonconformant"):
        run("hand", tmp_path, both)
    one = source(shk="var e; stderr 1; var s; stderr 0.3;", v="stderr 0;", obs="varobs s;")
    sn = np.sqrt(.7 ** 2 + .3 ** 2)
    want = {"y_e": by_hand(1, sn, .4)["y_e"]}
    assert off(irfs(run("hand", tmp_path, one)), want) > 0.01                     # the responses ignore it
    monkeypatch.setattr(rp, "AS_DYNARE", rp.AS_DYNARE - {"measurement_error_size", "responses_without_measurement_error"})
    run("hand", tmp_path, both)
    monkeypatch.setattr(rp, "AS_DYNARE", set())
    assert off(irfs(run("hand", tmp_path, one)), want) < 1e-6


A22 = """var y k u s; varexo e v; model(linear); k = 1.5*k(-1) - y + e; y(+1) = %s0.4*k(-1) + 0.3*u(-1); u = 0.7*u(-1) + v; s = k + 0.5*u; end;
shocks; var e; stderr 1; var v; stderr 0.5; end; %s
stoch_simul(order=1,partial_information,irf=8,contemporaneous_correlation,nograph);"""


def test_singular_block(tmp_path, monkeypatch):
    """The ordinary solution exists; the partial information solver divides by zero (Dynare 7.2: 'nonconformant arguments')."""
    from pydyn import results_pinfo as rp
    from pydyn.results import ResultsError
    with pytest.raises(ResultsError, match="A22"):
        run("m", tmp_path, A22 % ("", ""))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run("m", tmp_path, A22 % ("1e-14*y + ", ""))
    assert any("meaningless" in str(x.message) for x in w)
    monkeypatch.setattr(rp, "AS_DYNARE", set())
    with pytest.raises(ResultsError, match="A22"):
        run("m", tmp_path, A22 % ("1e-14*y + ", "varobs s;"))
    (a, ca, _), (b, cb, _) = full_and_ordinary(tmp_path, A22 % ("", ""))
    assert off(a, {k: v for k, v in b.items() if np.max(np.abs(v)) > 1e-10}) < 1e-12 and np.allclose(ca, cb, atol=1e-10)


def test_near_singular_matrix(monkeypatch):
    """rcond below 1e-8 but full rank: PI_gensys_singularC.m returns the matrix unchanged until it gives up."""
    from pydyn import partial_info as pi
    a0, a1, a2 = np.diag([0.0, 0.0, 0.5]), np.array([[1.0, 0, .2], [0, 3e-9, 1e-9], [.1, 0, 1.0]]), np.diag([.5, 1e-9, 0])
    PSI = np.array([[1.0], [0], [0]])
    with pytest.raises(pi.PartialInfoError, match="UAVinv"):
        pi.gensys(a0, a1, a2, PSI, 1)
    sol = pi.gensys(a0, a1, a2, PSI, 1, invert_near_singular=True)
    scaled = pi.gensys(a0, a1 * np.array([[1], [1e9], [1]]), a2 * np.array([[1], [1e9], [1]]), PSI, 1)          # the same equations
    assert sol.nmat is not None and np.allclose(sol.G1pi, scaled.G1pi) and np.allclose(sol.nmat, scaled.nmat)


def test_dynare_stops(tmp_path, monkeypatch):
    from pydyn import results_pinfo as rp
    from pydyn.results import ResultsError
    for text, what in ((source(cmd="noprint"), "PCL_varobs"), (source(cmd="nograph,nocorr"), "DELTA"),
                       (source(cmd="nograph,aim_solver"), "AIM solver is not compatible"), (source(cmd="nograph,spectral_density"), "order_var"),
                       (source(pre="set_param_value('rho',1.2);\nvarobs"), "indeterminacy")):
        with pytest.raises(ResultsError, match=what):
            run("hand", tmp_path, text)
    monkeypatch.setattr(rp, "AS_DYNARE", set())
    base = irfs(run("hand", tmp_path))
    for text in (source(cmd="noprint"), source(cmd="nograph,nocorr")):
        got = irfs(run("hand", tmp_path, text))
        assert all(np.array_equal(got[k], base[k]) for k in base)
    with pytest.raises(ResultsError, match="no stable equilibrium"):
        run("hand", tmp_path, source(pre="set_param_value('rho',1.2);\nvarobs"))


def test_parameters_of_the_steady_state_file(tmp_path, monkeypatch):
    from pydyn import results_pinfo as rp
    from pydyn.matlab import farr
    text = """var c a; varexo e; parameters ro g; ro=0.9; g=1; model; c = 0.4*c(+1)+a+g; a=ro*a(-1)+e; end;
steady_state_model; g=2; a=0; c=g/0.6; end; shocks; var e; stderr 1; end; varobs c;
stoch_simul(order=1,partial_information,nograph);"""
    assert farr(run("p", tmp_path, text).M_["params"])[1, 0] == 1
    monkeypatch.setattr(rp, "AS_DYNARE", set())
    assert farr(run("p", tmp_path, text).M_["params"])[1, 0] == 2


def test_refusals_and_messages(tmp_path):
    from pydyn.results import ResultsError
    head = "var c a y; varexo e n%s; parameters ro; ro=0.9; model(linear); c = 0.4*%s+a+n%s; y=c; a=ro*a(-1)+e; end;\n" \
           "shocks; var e; stderr 1; var n; stderr 1; end; varobs y;\nstoch_simul(order=1,partial_information,nograph);\n"
    with pytest.raises(ResultsError, match=r"does not support EXPECTATION\(0\)"):
        run("e", tmp_path, head % ("", "EXPECTATION(0)(c(+1))", ""))
    with pytest.raises(ResultsError, match="varexo_det"):
        run("d", tmp_path, head % ("; varexo_det d", "c(+1)", "+d"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run("hand", tmp_path, source(cmd="nograph,periods=100,hp_filter=1600"))
    assert any("does not use the options periods, hp_filter" in str(x.message) for x in w)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run("hand", tmp_path, source().replace("order=1,", ""))                    # (model(linear) sets the order: no warning)
        assert not any("forcing order=1" in str(x.message) for x in w)


def test_files(tmp_path):
    """The MAT-files of the two m-files."""
    res = run("hand", tmp_path)
    m = loadmat(open(tmp_path / "hand" / "Output" / "hand_PCL_moments", "rb"))
    f = loadmat(open(tmp_path / "hand_PCL_PtInfoIRFs_2_n", "rb"))
    assert m["COV_YR0"].shape == (5, 5) and m["AutoCOR_YRk"].shape == (5, 5) and m["COR_Y"].shape == (5, 5)
    assert np.array_equal(f["irfmat"][0, :8], irfs(res)["y_n"]) and f["irfst"].shape == (16, 9)
    assert float(res.options_["partial_information"]) == 0


def test_estimation_uses_the_full_information_likelihood(tmp_path):
    """dynare_estimation_1.m reads the option only to leave out the classical smoother."""
    text = (DATA / "hand.mod").read_text().split("varobs")[0] + """varobs s w;
stoch_simul(order=1,periods=120,irf=0,nograph,nomoments,noprint);
dd.s=oo_.endo_simul(3,:)'; dd.w=oo_.endo_simul(5,:)'; save('xd.mat','-struct','dd');
estimated_params; rho,0.8,0,0.99; end;
estimation(datafile=xd,order=1,mode_compute=4,nograph,mh_replic=0%s);"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a = run("casea", tmp_path, text % ",partial_information")
    assert any("full information" in str(x.message) for x in w)
    b = run("caseb", tmp_path, text % "")
    assert float(a.oo_["mle_mode"]["parameters"]["rho"]) == float(b.oo_["mle_mode"]["parameters"]["rho"])
    assert "SmoothedVariables" not in a.oo_ and "SmoothedVariables" in b.oo_


if __name__ == "__main__":
    out = {}
    for c in CASES:
        for k, v in collect(Path(sys.argv[1]) / f"{c}.mat").items():
            out[f"{c}|{k}"] = v
    np.savez_compressed(DATA / "expected.npz", **out)
    print(len(out), "arrays")
