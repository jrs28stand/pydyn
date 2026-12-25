# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The semi-structural functions (pydyn/semistructural) against Dynare 7.2 under Octave 8.4.

Each case (tests/data/semistructural/<case>.mod) runs the functions in MATLAB lines and saves ``x`` to out.mat; <case>.mat
is what Dynare saved.  Octave mode must give the same bits, the default mode the same numbers to rounding.
``python tests/test_semistructural.py`` rebuilds the references (needs Octave and the Dynare sources)."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

DATA = Path(__file__).resolve().parent / "data" / "semistructural"
CASES = ("estimators", "parse", "errmsg", "gibbs", "evaluate", "cherry1", "cherry2", "contrib")
DYNARE = os.environ.get("DYNARE_MATLAB", "/home/claude/dl/src72/matlab")
TOOLS = Path(__file__).resolve().parents[1] / "tools" / "replay_octave"
pytestmark = pytest.mark.filterwarnings("ignore")


def run(case, folder, **kw):
    import pydyn
    shutil.copy(DATA / f"{case}.mod", folder / f"{case}.mod")
    from pydyn import replay
    record = DATA / f"{case}.randg.jsonl"                     # Octave's randg draws, which Dynare does not seed
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings(), \
            replay.using(record) if record.exists() else contextlib.nullcontext():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(folder / f"{case}.mod", **kw)
    res.printed = out.getvalue()
    return res


def leaves(v, path="x"):
    """(path, array) of every leaf of a loadmat value."""
    if v is None:                                            # an empty array in a cell, as Octave writes it
        yield path, np.zeros((0, 0))
    elif v.dtype.names:
        for f in v.dtype.names:
            yield from leaves(v[f].flat[0], f"{path}.{f}")
    elif v.dtype == object:
        for i, item in enumerate(v.flat):
            yield from leaves(item, f"{path}{{{i}}}")
    else:
        yield path, v


def differences(folder, case, rtol):
    ref = dict(leaves(loadmat(DATA / f"{case}.mat")["x"]))
    got = dict(leaves(loadmat(folder / "out.mat")["x"]))
    assert sorted(ref) == sorted(got)
    bad = []
    for name, a in ref.items():
        b = got[name]
        if a.dtype.kind in "US":
            if a.tolist() != b.tolist():
                bad.append((name, a, b))
        elif a.shape != b.shape:
            bad.append((name, a.shape, b.shape))
        elif rtol == 0 and "density" not in name:
            if not np.array_equal(a, b, equal_nan=True):
                bad.append((name, float(np.nanmax(np.abs(a.astype(float) - b)))))
        else:       # kernel densities go through an FFT (FFTW in Octave, numpy's here): rounding in both modes
            a, b = a.astype(float), b.astype(float)
            scale = max(1.0, float(np.nanmax(np.abs(a[np.isfinite(a)]), initial=0)))
            if not np.allclose(a, b, rtol=max(rtol, 1e-12), atol=max(rtol, 1e-12) * scale, equal_nan=True):
                bad.append((name, float(np.nanmax(np.abs(a - b)))))
    return bad


@pytest.mark.parametrize("case", ["estimators", "parse", "gibbs", "evaluate"])
@pytest.mark.parametrize("exact", [True, False])
def test_against_dynare(case, exact, tmp_path):
    run(case, tmp_path, octave_exact=exact)
    # default mode: other factorisations, so agreement to rounding
    assert not differences(tmp_path, case, 0 if exact else 1e-9)


@pytest.mark.parametrize("exact", [True, False])
def test_error_messages(exact, tmp_path):
    run("errmsg", tmp_path, octave_exact=exact)
    ref = [str(m[0]) for m in loadmat(DATA / "errmsg.mat")["x"]["msg"][0, 0].ravel()]
    got = [str(m[0]) for m in loadmat(tmp_path / "out.mat")["x"]["msg"][0, 0].ravel()]
    assert len(ref) == len(got)
    for r, g in zip(ref, got):
        assert g.replace("\n", "\\n").strip() == r.replace("\n", "\\n").strip()


def numbers(text):
    import re
    token = re.compile(r"(?<![\w.])-?\d+\.\d+(?:e-?\d+)?")
    return token.sub("#", text), np.array([float(v) for v in token.findall(text)])


@pytest.mark.parametrize("case", ["cherry1", "cherry2"])
def test_cherrypick_and_aggregate(case, tmp_path):
    run(case, tmp_path, octave_exact=True)
    reference = json.loads((DATA / f"{case}.files.json").read_text())
    for name, text in reference.items():
        got = (tmp_path / name).read_text()
        (a, x), (b, y) = numbers(text), numbers(got)
        assert a == b, name
        # the PAC parameters differ in the last bit or two (pydyn/pac.py), and Octave's textscan reads 0.7 one bit high
        np.testing.assert_allclose(y, x, rtol=1e-12, atol=0, err_msg=name)


def test_plot_contributions(tmp_path):
    from pydyn import mlgfx
    res = run("contrib", tmp_path, octave_exact=True)
    (figure,) = mlgfx.render_all(res.I).values()
    axes = figure.axes[0]
    ref = loadmat(DATA / "contrib.mat")["x"][0, 0]
    bars = np.array([p.get_xy()[:4] for p in axes.patches])                 # one patch per bar, bottom-left first
    heights = (bars[:, 2, 1] - bars[:, 0, 1]).reshape(2, -1, len(ref["total"]))
    np.testing.assert_allclose(np.abs(heights[0]).T, np.abs(ref["neg"]), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.abs(heights[1]).T, np.abs(ref["pos"]), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(axes.lines[-1].get_ydata(), np.ravel(ref["total"]), rtol=1e-12, atol=1e-14)
    assert axes.get_title() == "Decomposition of ffr"
    assert [t.get_text() for t in axes.get_legend().get_texts()] == ["cpi", "e1", "ffr", "unrate", "ffr"]


def test_loaded_only_when_used(tmp_path):
    """``import pydyn`` and an ordinary run do not load the optional package."""
    (tmp_path / "m.mod").write_text("var y; varexo e; model; y = 0.5*y(-1) + e; end; shocks; var e = 1; end;\n"
                                    "stoch_simul(order=1, noprint, nograph);\n")
    code = ("import sys, pydyn\nassert 'pydyn.semistructural' not in sys.modules\npydyn.dynare('m.mod')\n"
            "assert not [m for m in sys.modules if m.startswith('pydyn.semistructural')]")
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True, capture_output=True,
                   env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})


# ----------------------------------------------------------------------------- use from Python
@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    d = tmp_path_factory.mktemp("api")
    text = (DATA / "parse.mod").read_text()
    (d / "api.mod").write_text(text[:text.index("verbatim;")])
    import pydyn
    return pydyn.dynare(d / "api.mod")


def data():
    t = np.arange(1, 81.0)
    return np.column_stack([2 + np.cos(t * 0.7) + 0.01 * t, 3 + np.sin(t * 1.3), 2 + 0.5 * np.cos(t * 2.1),
                            np.sin(t * 3.7) + 0.2 * np.cos(t), np.cos(t * 0.45)])


def test_python_api(workspace):
    from pydyn import semistructural as ss
    ws = workspace
    ds = ss.dseries(data(), "2000Q1", ["y", "x", "w", "u", "s"], workspace=ws)
    out = ss.dyn_ols(ws, ds, eqtags=["e1"])
    assert "e1_FIT" in out.names
    u = data()[:, 3]
    X = np.column_stack([data()[1:, 1], u[:-1]])
    beta = np.linalg.lstsq(X, data()[1:, 0], rcond=None)[0]
    np.testing.assert_allclose(np.ravel(ws.oo_["ols"]["e1"]["beta"]), beta, rtol=1e-10)
    np.testing.assert_allclose(np.ravel(ws.M_["params"])[:2], beta, rtol=1e-10)
    out = ss.evaluate(ws, ds, "e1", ss.dates("2001Q1"), ss.dates("2005Q4"))[0]
    assert out.nobs == 80
    both = ss.dseries(np.column_stack([data(), np.zeros(80)]), "2000Q1", ["y", "x", "w", "u", "s", "e1"], workspace=ws)
    contribution, names = ss.plot_contributions(ws, "e1", both, both)
    assert names == ["e1", "u", "x"]                    # the variables of the right-hand side, sorted
    assert np.nanmax(np.abs(contribution)) == 0


# ----------------------------------------------------------------------------- statsmodels as an independent check
def test_statsmodels(workspace):
    """Coefficients and statistics against statsmodels, with each difference of convention."""
    sm = pytest.importorskip("statsmodels.api")
    from statsmodels.stats.stattools import durbin_watson
    from pydyn import semistructural as ss
    ws = workspace
    ds = ss.dseries(data(), "2000Q1", ["y", "x", "w", "u", "s"], workspace=ws)
    y, x, u, s = (data()[:, i] for i in (0, 1, 3, 4))
    ss.dyn_ols(ws, ds, eqtags=["e1"], model_name=["sm1"])
    fit = sm.OLS(y[1:], np.column_stack([x[1:], u[:-1]])).fit()
    o = ws.oo_["ols"]["sm1"]
    np.testing.assert_allclose(np.ravel(o["beta"]), fit.params, rtol=1e-10)
    np.testing.assert_allclose(np.ravel(o["resid"].data), fit.resid, rtol=1e-8, atol=1e-12)
    # Dynare: s2 = SSR / nobs (statsmodels divides by nobs - k); standard errors with nobs - k, as statsmodels
    np.testing.assert_allclose(o["s2"], fit.ssr / fit.nobs, rtol=1e-10)
    np.testing.assert_allclose(np.ravel(o["stderr"]), fit.bse, rtol=1e-10)
    np.testing.assert_allclose(np.ravel(o["tstat"]), fit.tvalues, rtol=1e-10)
    np.testing.assert_allclose(o["dw"], durbin_watson(fit.resid), rtol=1e-10)
    # Dynare: R^2 is always centred (statsmodels: uncentred without a constant)
    r2 = 1 - fit.ssr / np.sum((y[1:] - y[1:].mean()) ** 2)
    np.testing.assert_allclose(o["R2"], r2, rtol=1e-10)
    np.testing.assert_allclose(o["adjR2"], 1 - (1 - r2) * (fit.nobs - 1) / (fit.nobs - 2), rtol=1e-10)

    # sur: feasible GLS, iterated to convergence, against statsmodels' GLS with Dynare's final covariance
    ss.sur(ws, ds, eqtags=["e1", "e5"], model_name="sm2")
    o = ws.oo_["sur"]["sm2"]
    X = np.zeros((2 * 79, 3))
    X[:79, 0], X[:79, 1], X[79:, 2] = x[1:], u[:-1], x[:-1] - u[:-1]
    Y = np.concatenate([y[1:], s[1:]])
    beta = np.ravel(o["beta"])
    E = (Y - X @ beta).reshape(79, 2, order="F")
    omega = E.T @ E / 79
    gls = sm.GLS(Y, X, sigma=np.kron(omega, np.eye(79))).fit()
    np.testing.assert_allclose(beta, gls.params, rtol=1e-6)
    # Dynare's standard errors are not the GLS ones: s2 (X'X)^-1 of the unweighted system (docs, bugs awaiting a ruling)
    ssr = np.sum((Y - X @ beta) ** 2)
    np.testing.assert_allclose(np.ravel(o["stderr"]), np.sqrt(ssr / 79 * np.diag(np.linalg.inv(X.T @ X))), rtol=1e-8)
    assert not np.allclose(np.ravel(o["stderr"]), gls.bse, rtol=0.05)


# ----------------------------------------------------------------------------- the references
def rebuild():
    env = {**os.environ, "GLIBC_TUNABLES": "glibc.rtld.execstack=2"}
    env.setdefault("DYNARE_PREPROCESSOR", str(Path(DYNARE).parent / "build-octave/preprocessor/src/dynare-preprocessor"))
    for case in CASES:
        d = Path(tempfile.mkdtemp())
        shutil.copy(DATA / f"{case}.mod", d)
        env["PYDYN_REPLAY_RECORD"] = str(d / "record.jsonl")
        stubs = f" addpath('{DATA / 'plotstubs'}');" if case == "contrib" else ""      # no graphics toolkit needed
        script = f"addpath('{DYNARE}'); addpath('{TOOLS}');{stubs} try; dynare {case}; catch err; disp(err.message); end"
        r = subprocess.run(["octave", "--no-gui", "--no-init-file", "--quiet", "--eval", script], cwd=d, env=env,
                           capture_output=True, text=True)
        if case.startswith("cherry"):
            files = sorted(d.glob("simulation-files*/*.inc")) + sorted(d.glob("toto*.mod"))
            assert files, r.stdout[-3000:]
            (DATA / f"{case}.files.json").write_text(json.dumps({str(f.relative_to(d)): f.read_text() for f in files}))
        else:
            assert (d / "out.mat").exists(), r.stdout[-3000:]
            shutil.copy(d / "out.mat", DATA / f"{case}.mat")
        if (d / "record.jsonl").exists() and case == "gibbs":
            shutil.copy(d / "record.jsonl", DATA / f"{case}.randg.jsonl")
        print(case, "rebuilt")


if __name__ == "__main__":
    rebuild()
