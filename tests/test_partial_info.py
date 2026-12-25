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
def test_default_arithmetic(name, tmp_path, expected):
    from pydyn import reflapack
    got = result(run(name, tmp_path, replicate_dynare_bugs=True), tmp_path)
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


KEY = "partial_information_measurement_error"


def off(result, truth):
    return max(np.max(np.abs(result[k] - w)) / np.max(np.abs(w)) for k, w in truth.items())


def setting(text, value):
    return text.replace("stoch_simul(", f"options_.{KEY} = {value};\nstoch_simul(")


def ran(*args, **kw):
    """``(result, ids of the DynareBugWarnings, messages)``."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = run(*args, **kw)
    text = [str(x.message) for x in w]
    return res, sorted(set(re.findall(r"#dynare-bug-([\w-]+)", " ".join(text)))), text


def test_the_solution_by_hand(tmp_path):
    """No measurement error is added: exact to rounding, also with shocks a thousand times smaller.  Dynare's added error of 1e-6 is 20 to
    40% off there."""
    want = by_hand(1e-3, .7e-3, .4e-3)
    assert off(irfs(run("hand", tmp_path)), by_hand(1, .7, .4)) < 1e-13
    res, ids, text = ran("scaled", tmp_path)
    assert off(irfs(res), want) < 1e-13
    assert ids == ["pinfo-added-measurement-error"] and sum("pinfo-added-measurement-error" in t for t in text) == 1
    assert all(s in text[-1] + " ".join(text) for s in (KEY, "1e-6", "pydyn adds none"))
    res, ids, text = ran("scaled", tmp_path, replicate_dynare_bugs=True)
    assert off(irfs(res), want) > 0.3 and ids == ["pinfo-added-measurement-error"] and any("REPRODUCING" in t for t in text)


@pytest.mark.parametrize("name", ["hand", "scaled", "ar2", "sing"])
def test_the_measurement_error_set_to_dynares(name, tmp_path, expected):
    """1e-6 set explicitly gives Dynare's numbers: to its accuracy in the default mode, bit for bit with the bugs reproduced."""
    from pydyn import reflapack
    text = setting((DATA / f"{name}.mod").read_text(), "1e-6")
    want = {k: v for k, v in expected[name].items() if k.startswith(("irfs.", "autocorr", "contemp"))}
    res, ids, _ = ran(name, tmp_path, text)
    assert ids == []
    got = result(res, tmp_path)
    for k, w in want.items():
        assert np.allclose(got[k], w, rtol=1e-6, atol=1e-8 * np.max(np.abs(w), initial=0)), k
    if reflapack.available():
        res, ids, _ = ran(name, tmp_path, text, octave_exact=True, replicate_dynare_bugs=True)
        assert ids == []
        got = result(res, tmp_path)
        assert all(np.array_equal(got[k], w) for k, w in want.items())


def test_the_measurement_error_setting(tmp_path):
    """A scalar or a vector in the order of varobs, from a MATLAB line or as a keyword; a vector entry of zero adds nothing; an error that
    varobs s w declare themselves keeps its value."""
    from pydyn.results import ResultsError
    sn = np.sqrt(.7 ** 2 + .3 ** 2)                              # an error of s is a larger shock n
    want = by_hand(1, sn, .4)["y_e"]

    def y_e(res):
        return irfs(res)["y_e"]
    hand = source()
    for text in (setting(hand, "[0.09 0]"), setting(hand, "[0.09; 0]"),
                 source(shk="var e; stderr 1; var s; stderr 0.3;"), setting(source(shk="var e; stderr 1; var s; stderr 0.3;"), "[0.5 0]")):
        res, ids, _ = ran("hand", tmp_path, text)
        assert "pinfo-added-measurement-error" not in ids and np.allclose(y_e(res), want, rtol=1e-12, atol=0)
    base = y_e(run("hand", tmp_path, setting(hand, "0.09")))
    assert np.allclose(base, want, rtol=1e-12)                           # (the error of w does not change the response to e)
    assert not np.allclose(irfs(run("hand", tmp_path, setting(hand, "0.09")))["y_v"], irfs(run("hand", tmp_path))["y_v"], rtol=1e-3)
    res = run("hand", tmp_path)
    res.stoch_simul(["y"], partial_information=True, irf=8, partial_information_measurement_error=0.09)
    assert np.array_equal(y_e(res), base)
    res.stoch_simul(["y"], partial_information=True, irf=8, partial_information_measurement_error=[0.09, 0.0])
    assert np.allclose(y_e(res), want, rtol=1e-12, atol=0)
    res.stoch_simul(["y"], partial_information=True, irf=8, partial_information_measurement_error=0)
    assert np.allclose(y_e(res), by_hand(1, .7, .4)["y_e"], rtol=1e-12, atol=0)
    for bad in ("-1e-6", "NaN", "Inf", "[1 2 3]", "'a'", "[1e-6 -1]"):
        with pytest.raises(ResultsError, match="variance of a measurement error"):
            run("hand", tmp_path, setting(hand, bad))
    # with the bugs reproduced an explicit value is used too; an explicit zero adds nothing
    assert np.allclose(y_e(run("hand", tmp_path, setting(hand, "0.09"), replicate_dynare_bugs=True)), base, rtol=1e-8)
    assert np.allclose(y_e(run("hand", tmp_path, setting(hand, "0"), replicate_dynare_bugs=True)), by_hand(1, .7, .4)["y_e"], rtol=1e-12)


@pytest.mark.parametrize("extra", ["s2 = s; a = y - y(-1);", "s2 = s + 2*w; a = y - y(-1);", "s2 = 0*s; a = y - y(-1);",
                                   "s2 = w(-1) - rhow*w(-2); a = y - y(-1);", "s2 = 1e-4*s; a = y - y(-1);"])
def test_observed_variables_without_information(extra, tmp_path):
    """A copy, a combination, a constant, an already revealed past shock and a copy in other units change nothing."""
    text = source().replace("var y z s a w;", "var y z s a w s2;").replace("a = y - y(-1);", extra)
    want = irfs(run("hand", tmp_path))
    res = run("hand", tmp_path, text.replace("varobs s w;", "varobs s w s2;"))
    got = irfs(res)
    assert max(np.max(np.abs(got[k] - v)) for k, v in want.items()) < 1e-12


@pytest.mark.parametrize("value", ["1e-14", "1e-9", "1e-6"])
def test_an_error_on_dependent_observed_variables(value, tmp_path):
    """A small error where observed variables are linear combinations of each other: the doubling algorithm or the generalised inverse, both
    near the solution without error."""
    text = source().replace("var y z s a w;", "var y z s a w s2;").replace("a = y - y(-1);", "a = y - y(-1); s2 = s + 2*w;")
    want = irfs(run("hand", tmp_path))
    got = irfs(run("hand", tmp_path, setting(text.replace("varobs s w;", "varobs s w s2;"), value)))
    assert max(np.max(np.abs(got[k] - v)) for k, v in want.items()) < max(1e-9, 10 * float(value))


def test_small_and_large_shocks_together(tmp_path):
    """Two copies of the hand-solved model side by side, the shocks of the second a hundred thousand times smaller: each to its own accuracy."""
    text = """var y z s a w y2 z2 s2 w2; varexo e n v e2 n2 v2;
model(linear);
y = 0.9*y(+1) + z + 0.3*w; z = 0.8*z(-1) + e; s = z + n; a = y - y(-1); w = 0.5*w(-1) + v;
y2 = 0.9*y2(+1) + z2 + 0.3*w2; z2 = 0.8*z2(-1) + e2; s2 = z2 + n2; w2 = 0.5*w2(-1) + v2;
end;
shocks; var e; stderr 1; var n; stderr 0.7; var v; stderr 0.4; var e2; stderr 1e-5; var n2; stderr 0.7e-5; var v2; stderr 0.4e-5; end;
varobs s w s2 w2;
stoch_simul(order=1,partial_information,irf=8,nograph,nomoments);"""
    got = irfs(run("m", tmp_path, text))
    assert off(got, by_hand(1, .7, .4)) < 1e-12
    small = {k.replace("y_", "y2_") + "2": v for k, v in by_hand(1e-5, .7e-5, .4e-5).items()}
    assert off(got, small) < 1e-8


def test_a_negligible_measurement_error_is_not_ignored_silently(tmp_path):
    """Below 1e-10 of the largest shock variance an error counts as zero where the generalised inverse is used: a warning names the
    variable, once per run (moments and responses both reach it)."""
    text = (DATA / "hand.mod").read_text()
    want = irfs(run("hand", tmp_path))

    def zeroed(change):
        res, _, said = ran("hand", tmp_path, change)
        return res, [t for t in said if "treated as zero" in t]

    res, said = zeroed(setting(text, "[1e-12 0]"))
    assert len(said) == 1 and "measurement error of s (1e-12)" in said[0]
    assert off(irfs(res), want) < 1e-13
    assert len(zeroed(setting(text, "[1e-12 0]"))[1]) == 1                     # the next run says it again
    _, said = zeroed(text.replace("varobs s w;", "varobs s w;\nshocks; var w; stderr 1e-7; end;"))   # declared, not the setting
    assert len(said) == 1 and "measurement error of w (1e-14)" in said[0]
    for value in ("[1e-6 0]", "0", "1e-9"):                                    # used, none given, small but every variable has one
        assert zeroed(setting(text, value))[1] == []


def test_riccati_not_converging(tmp_path):
    """A random walk that the observed variable does not reveal: its error variance grows for ever."""
    from pydyn import partial_info as pi
    A, D, Q = np.eye(2), np.array([[0.0, 1.0]]), np.eye(2)
    with pytest.raises(pi.PartialInfoError, match="did not converge"):
        pi._riccati_singular(A, D, Q, np.zeros((1, 1)), np.ones(1))


def full_and_ordinary(tmp_path, text, **kw):
    """The same file with everything observed and without partial_information."""
    from pydyn.matlab import farr
    out = []
    for t in (text, text.replace("partial_information,", "")):
        r = run(f"case{len(list(tmp_path.glob('*.mod')))}", tmp_path, t, **kw)
        out.append((irfs(r), farr(r.oo_["contemporaneous_correlation"]), farr(r.oo_["autocorr"].items[2])))
    return out


@pytest.mark.parametrize("name,key", [("novarobs", None), ("corrsh", "pinfo-responses-correlated-shocks"), ("rbclog", "pinfo-loglinear"),
                                      ("leads", None), ("sing", None), ("unit", "pinfo-unit-root-moments")])
def test_everything_observed_is_the_ordinary_solution(name, key, tmp_path):
    text = re.sub(r"varobs [^;]*;", "", (DATA / f"{name}.mod").read_text())

    def differences():
        (a, ca, aa), (b, cb, ab) = out
        return (off(a, {k: v for k, v in b.items() if np.max(np.abs(v)) > 1e-10}),
                np.allclose(ca, cb, atol=1e-5, equal_nan=True) and np.allclose(aa, ab, atol=1e-5, equal_nan=True))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = full_and_ordinary(tmp_path, text)
    off_, same = differences()
    assert off_ < 1e-12 and same
    said = " ".join(str(x.message) for x in w)
    assert "pinfo-added-measurement-error" not in said and (key is None or key in said)
    if key:
        out = full_and_ordinary(tmp_path, text, replicate_dynare_bugs=True)
        off_, same = differences()
        assert off_ > 0.01 or not same


def test_measurement_errors(tmp_path):
    """Dynare stops with two observed variables; corrected, a measurement error of s is the same as a larger shock n."""
    from pydyn.results import ResultsError
    both = source(shk="var e; stderr 1; var s; stderr 0.3; var w; stderr 0.2;")
    with pytest.raises(ResultsError, match="nonconformant"):
        run("hand", tmp_path, both, replicate_dynare_bugs=True)
    res, ids, _ = ran("hand", tmp_path, both)
    assert ids == ["pinfo-measurement-error-rows", "pinfo-responses-no-measurement-error"]
    one = source(shk="var e; stderr 1; var s; stderr 0.3;", v="stderr 0;", obs="varobs s;")
    want = {"y_e": by_hand(1, np.sqrt(.7 ** 2 + .3 ** 2), .4)["y_e"]}
    assert off(irfs(run("hand", tmp_path, one)), want) < 1e-12
    res, ids, _ = ran("hand", tmp_path, one, replicate_dynare_bugs=True)
    assert off(irfs(res), want) > 0.01 and "pinfo-responses-no-measurement-error" in ids      # the responses ignore it


A22 = """var y k u s; varexo e v; model(linear); k = 1.5*k(-1) - y + e; y(+1) = %s0.4*k(-1) + 0.3*u(-1); u = 0.7*u(-1) + v; s = k + 0.5*u; end;
shocks; var e; stderr 1; var v; stderr 0.5; end; %s
stoch_simul(order=1,partial_information,irf=8,contemporaneous_correlation,nograph);"""


def test_singular_block(tmp_path):
    """The ordinary solution exists; the partial information solver divides by zero (Dynare 7.2: 'nonconformant arguments')."""
    from pydyn.results import ResultsError
    for kw in ({}, {"replicate_dynare_bugs": True}):
        with pytest.raises(ResultsError, match="A22"):
            run("m", tmp_path, A22 % ("", "varobs s;"), **kw)
    _, ids, _ = ran("m", tmp_path, A22 % ("1e-14*y + ", ""), replicate_dynare_bugs=True)
    assert "pinfo-singular-block" in ids
    for text in (A22 % ("1e-14*y + ", "varobs s;"), setting(A22 % ("", ""), "1e-6")):
        with pytest.raises(ResultsError, match="A22"):
            run("m", tmp_path, text)
    (a, ca, _), (b, cb, _) = full_and_ordinary(tmp_path, A22 % ("", ""))
    assert off(a, {k: v for k, v in b.items() if np.max(np.abs(v)) > 1e-10}) < 1e-12 and np.allclose(ca, cb, atol=1e-10)


def near_singular():
    a0, a1, a2 = np.diag([0.0, 0.0, 0.5]), np.array([[1.0, 0, .2], [0, 3e-9, 1e-9], [.1, 0, 1.0]]), np.diag([.5, 1e-9, 0])
    return a0, a1, a2, np.array([[1.0], [0], [0]])


def test_near_singular_matrix():
    """rcond below 1e-8 but full rank: PI_gensys_singularC.m returns the matrix unchanged until it gives up."""
    from pydyn import dynare_bugs as DB
    from pydyn import partial_info as pi
    a0, a1, a2, PSI = near_singular()
    for replicate in (False, True):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            invert = lambda: not DB.dynare_bug("pinfo-near-singular", replicate, DB.Run())     # noqa: E731
            if replicate:
                with pytest.raises(pi.PartialInfoError, match="UAVinv"):
                    pi.gensys(a0, a1, a2, PSI, 1, invert)
            else:
                sol = pi.gensys(a0, a1, a2, PSI, 1, invert)
        assert any("pinfo-near-singular" in str(x.message) for x in w)
    scaled = pi.gensys(a0, a1 * np.array([[1], [1e9], [1]]), a2 * np.array([[1], [1e9], [1]]), PSI, 1,         # the same equations
                       lambda: pytest.fail("not asked for a matrix that is well conditioned"))
    assert sol.nmat is not None and np.allclose(sol.G1pi, scaled.G1pi) and np.allclose(sol.nmat, scaled.nmat)


def test_dynare_stops(tmp_path):
    from pydyn.results import ResultsError
    for text, what in ((source(cmd="nograph,aim_solver"), "AIM solver is not compatible"),
                       (source(cmd="nograph,spectral_density"), "order_var")):
        with pytest.raises(ResultsError, match=what):
            run("hand", tmp_path, text)
    base = irfs(run("hand", tmp_path))
    for text, what, key in ((source(cmd="noprint"), "PCL_varobs", "pinfo-noprint"), (source(cmd="nograph,nocorr"), "DELTA", "pinfo-nocorr")):
        res, ids, _ = ran("hand", tmp_path, text)
        assert key in ids and all(np.array_equal(irfs(res)[k], base[k]) for k in base)
        with pytest.raises(ResultsError, match=what):
            run("hand", tmp_path, text, replicate_dynare_bugs=True)
    explosive = source(pre="set_param_value('rho',1.2);\nvarobs")
    for kw, what in (({}, "no stable equilibrium"), ({"replicate_dynare_bugs": True}, "indeterminacy")):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with pytest.raises(ResultsError, match=what):
                run("hand", tmp_path, explosive, **kw)
        assert any("pinfo-explosive-info" in str(x.message) for x in w)


def test_parameters_of_the_steady_state_file(tmp_path):
    from pydyn.matlab import farr
    text = """var c a; varexo e; parameters ro g; ro=0.9; g=1; model; c = 0.4*c(+1)+a+g; a=ro*a(-1)+e; end;
steady_state_model; g=2; a=0; c=g/0.6; end; shocks; var e; stderr 1; end; varobs c;
stoch_simul(order=1,partial_information,nograph);"""
    for kw, g in (({}, 2), ({"replicate_dynare_bugs": True}, 1)):
        res, ids, _ = ran("p", tmp_path, text, **kw)
        assert farr(res.M_["params"])[1, 0] == g and "pinfo-steady-state-parameters" in ids


def test_row_of_observed_names(tmp_path):
    text = (DATA / "rowobs.mod").read_text()
    for kw in ({}, {"replicate_dynare_bugs": True}):
        _, ids, _ = ran("rowobs", tmp_path, text, **kw)
        assert "pinfo-varobs-row" in ids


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
