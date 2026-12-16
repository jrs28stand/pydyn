# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""``mode_compute=6`` (Dynare's gmhmaxlik.m and gmhmaxlik_core.m), bit for bit against Dynare 7.2 under Octave 8.4.

* ``tests/data/mc6/gmhmaxlik_synthetic.m`` calls Dynare's own ``gmhmaxlik`` on a three-parameter objective for 18 sets of options and
  starting points (``gmhmaxlik_synthetic_octave.txt`` is its output: mode, Hessian, scale, objective value at the mode and the
  number of evaluations, as the 16 hex digits of ``num2hex``); every branch of the two functions is taken by one of the calls
  (out-of-bounds proposals, the early exit of the tuning phase after five acceptance rates in the band, the scale divided by
  ten after no acceptance, the reduction of the scale and the exit of the climbing phase, ``previous``/``prior``/``identity``,
  a fractional ``NumberOfMh``, the error and warning messages).
* ``mc6_a`` to ``mc6_g`` are Dynare's ``optimizers/fs2000_6`` with short ``optim`` settings (same model, data and priors),
  each run under Octave 8.4 + Dynare 7.2 (``octave_reference.json``): ``oo_.posterior.optimization.{mode, Variance,
  log_density}``, ``options_.mh_jscale`` (the saved scale) and ``funcCount`` are equal to the last bit.  Each option takes at
  least two values in these runs: ``NumberOfMh`` 1, 2, 3; ``ncov-mh`` 100 to 300; ``nscale-mh`` 500 to 1500;
  ``nclimb-mh`` 0 to 100; ``InitialCovarianceMatrix`` ``identity``, ``prior`` and ``previous`` (a second run from the mode file's
  Hessian); ``AcceptanceRateTarget`` 0.25 and 0.44.
"""
import json
import math
import shutil
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.gmhmaxlik import gmhmaxlik, GmhmaxlikError
from pydyn.octave_rng import OctaveRandom

pytestmark = pytest.mark.octave_exact

DATA = Path(__file__).resolve().parent / "data" / "mc6"
REF = json.loads((DATA / "octave_reference.json").read_text())


def _hex(v):
    return struct.pack(">d", float(v)).hex()


# ------------------------------------------------------------------------------------------------ the function, in isolation
def _obj(x):
    d = x - np.array([0.4, -0.2, 1.1])
    d1, d2, d3 = float(d[0]), float(d[1]), float(d[2])
    return 0.5 * (d1 * d1 / 0.04 + d2 * d2 / 0.09 + d3 * d3 / 0.25) + 0.3 * d1 * d2 + 0.1 * d2 * d3 * d3


_X0 = np.array([0.3, 0.1, 0.9])
_B = np.array([[-5, 5], [-5, 5], [-5, 5]], float)
_HPREV = np.array([[30, -3, 0], [-3, 12, 0], [0, 0, 4]], float)
_PS = np.array([0.5, 0.3, np.inf])
_SYN = {
    "c1": (11, None, 0.4, _B, {"NumberOfMh": 2, "ncov-mh": 200, "nscale-mh": 700, "nclimb-mh": 50}),
    "c2": (12, _HPREV, 0.3, _B, {"NumberOfMh": 1, "ncov-mh": 300, "nscale-mh": 1000, "nclimb-mh": 200}),
    "c3": (13, _HPREV, 0.5, _B, {"NumberOfMh": 2, "ncov-mh": 150, "nscale-mh": 600, "nclimb-mh": 100,
                                 "InitialCovarianceMatrix": "identity", "AcceptanceRateTarget": 0.25}),
    "c4": (14, None, 0.4, _B, {"NumberOfMh": 3, "ncov-mh": 100, "nscale-mh": 500, "nclimb-mh": 0, "InitialCovarianceMatrix": "prior"}),
    "c5": (15, None, 0.4, np.array([[0.2, 0.6], [-0.3, 0.3], [0.7, 1.3]]),
           {"NumberOfMh": 2, "ncov-mh": 200, "nscale-mh": 500, "nclimb-mh": 400}),
    "c6": (16, _HPREV, 0.4, _B, {"NumberOfMh": 2, "ncov-mh": 400, "nscale-mh": 8000, "nclimb-mh": 1000,
                                 "InitialCovarianceMatrix": "previous", "AcceptanceRateTarget": 0.44}),
    "c7": (17, None, 0.4, _B, {"NumberOfMh": 2.5, "ncov-mh": 120, "nscale-mh": 500, "nclimb-mh": 30}),
    "c15": (25, None, 0.4, _B, {"NumberOfMh": 1, "ncov-mh": 50, "nscale-mh": 500, "nclimb-mh": 20}),
    "c16": (26, None, 0.4, _B, {"NumberOfMh": 0, "ncov-mh": 50, "nscale-mh": 500, "nclimb-mh": 20}),
    "c17": (27, None, 2.0, np.array([[0.25, 0.45], [-0.1, 0.3], [0.85, 1.0]]),
            {"NumberOfMh": 1, "ncov-mh": 100, "nscale-mh": 500, "nclimb-mh": 3000}),
    "c18": (28, None, 0.4, _B, {"NumberOfMh": 2, "ncov-mh": 60, "nscale-mh": 500, "nclimb-mh": 100, "InitialCovarianceMatrix": "identity"}),
    "c8": (18, None, 0.4, _B, {"NumberOfMh": 1, "ncov-mh": 100, "nscale-mh": 2000, "nclimb-mh": 2000}),
    "c9": (19, None, 50, _B, {"NumberOfMh": 1, "ncov-mh": 100, "nscale-mh": 1000, "nclimb-mh": 100}),
    "c10": (20, None, 0.4, _B, {"NumberOfMh": 1, "ncov-mh": 50, "nscale-mh": 500, "nclimb-mh": 60000}),
    "c11": (21, None, 0.4, _B, {"InitialCovarianceMatrix": "previous"}),
    "c12": (22, None, 0.4, _B, {"AcceptanceRateTarget": 2}),
    "c13": (23, None, 0.4, _B, {"NumberOfMh": 1, "ncov-mh": 50, "nscale-mh": 500, "nclimb-mh": 20, "foo": 3}),
    "c14": (24, None, 0.4, _B, {"InitialCovarianceMatrix": "foo"}),
}
_SYN_REF = {ln.split("|")[0]: ln.rstrip("\n").split("|") for ln in (DATA / "gmhmaxlik_synthetic_octave.txt").read_text().splitlines()}


@pytest.mark.parametrize("name", list(_SYN))
def test_gmhmaxlik_is_dynares_on_a_synthetic_objective(name):
    seed, hinit, scale0, bounds, optim = _SYN[name]
    ref = _SYN_REF[name]
    rng = OctaveRandom(seed)
    ps = np.array([np.nan, 0.3, 1.0]) if name == "c15" else _PS         # a NaN prior standard deviation: chol fails
    if ref[1] == "ERR":
        with pytest.raises(GmhmaxlikError) as ei:
            gmhmaxlik(_obj, _X0, hinit, scale0, bounds, ps, optim, rng, replicate_dynare_bugs=True)
        assert str(ei.value) == ref[2]
        return
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pm, hess, sc, mv, fc = gmhmaxlik(_obj, _X0, hinit, scale0, bounds, ps, optim, rng, replicate_dynare_bugs=True)
    if name == "c13":                                             # the warning of Dynare, as pydyn gives its warnings
        assert [str(x.message) for x in w] == ["gmhmaxlik: Unknown option (foo)!"]
    got = [name, ",".join(_hex(v) for v in pm), ",".join(_hex(v) for v in hess.reshape(-1, order="F")), _hex(sc), str(fc), _hex(mv)]
    assert got == ref


def test_the_synthetic_calls_take_every_branch():
    """The claim in the module docstring, checked by tracing the statements of pydyn/gmhmaxlik.py that none of the calls
    reaches: only the module constant, the non-Octave-mode fallbacks of the Cholesky factor and the NaN guard are left."""
    import ast
    import sys
    import pydyn.gmhmaxlik as G
    path = G.__file__
    text = Path(path).read_text()
    hit = set()

    def tracer(frame, ev, arg):
        if frame.f_code.co_filename == path and ev == "line":
            hit.add(frame.f_lineno)
        return tracer
    sys.settrace(tracer)
    try:
        for name, (seed, hinit, scale0, bounds, optim) in _SYN.items():
            ps = np.array([np.nan, 0.3, 1.0]) if name == "c15" else _PS
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    gmhmaxlik(_obj, _X0, hinit, scale0, bounds, ps, optim, OctaveRandom(seed), replicate_dynare_bugs=True)
                except GmhmaxlikError:
                    pass
    finally:
        sys.settrace(None)
    stmts = set()
    for n in ast.walk(ast.parse(text)):
        if isinstance(n, ast.stmt) and not isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
            if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)):
                stmts.add(n.lineno)
    missed = sorted(stmts - hit)
    lines = text.splitlines()
    left = [lines[i - 1].strip() for i in missed]
    allowed = ("DEFAULTS = ", 'raise GmhmaxlikError(f"operator *', "U = np.triu(A)", "try:", "return np.linalg.cholesky(", "return None")
    assert all(ln.startswith(allowed) for ln in left), left


# ------------------------------------------------------------------------------------------------ through estimation
def _run(tmp_path, name, rep=True):
    for f in DATA.iterdir():
        if f.suffix in (".mod", ".inc") or f.name == "fsdat_simul.m":
            shutil.copy(f, tmp_path / f.name)
    return pydyn.dynare(str(tmp_path / f"{name}.mod"), replicate_dynare_bugs=rep)


def _check(r, name, count=True):
    ref = REF[name]
    opt = r.oo_["posterior"]["optimization"]
    assert [_hex(v) for v in np.ravel(opt["mode"])] == ref["mode"]
    assert [_hex(v) for v in np.ravel(opt["Variance"])] == ref["Variance"]
    if ref["log_density"] is not None:
        assert _hex(float(np.ravel(opt["log_density"])[0])) == ref["log_density"]
    assert _hex(float(np.ravel(r.options_["mh_jscale"])[0])) == ref["mh_jscale"]
    assert [_hex(np.ravel(r.oo_["posterior_mode"]["parameters"]["alp"])[0])] == [ref["posterior_mode_alp"]]
    if count:
        assert r._est_ctx["mode"].nfev == ref["funcCount"]


@pytest.mark.parametrize("name", ["mc6_a", "mc6_b", "mc6_c"])
def test_mode_compute_6_of_fs2000_with_short_settings_is_dynares(tmp_path, name):
    """The mode, the covariance (``oo_.posterior.optimization.Variance`` is the inverse of the Hessian gmhmaxlik returns),
    the objective at the mode, the tuned scale and the number of evaluations equal Dynare's under Octave."""
    r = _run(tmp_path, name)
    _check(r, name)
    out = tmp_path / name / "Output"
    assert (out / f"{name}_mode.mat").is_file() and (out / f"{name}_optimal_mh_scale_parameter.mat").is_file()


def test_the_prior_covariance_and_a_target_rate(tmp_path):
    """``InitialCovarianceMatrix='prior'``, ``NumberOfMh=3``, ``AcceptanceRateTarget=0.44`` (5667 evaluations)."""
    _check(_run(tmp_path, "mc6_d"), "mc6_d")


def test_the_scale_and_the_mode_file_are_read_by_the_next_estimation(tmp_path):
    """``mc6_e``: the second ``estimation`` takes the mode (and Hessian) from the first run's mode file and the scale from
    ``scale_file``, as Dynare's own fs2000_6 does."""
    r = _run(tmp_path, "mc6_e")
    _check(r, "mc6_e", count=False)
    from scipy.io import loadmat
    sc = loadmat(str(tmp_path / "mc6_e" / "Output" / "mc6_e_optimal_mh_scale_parameter.mat"))["Scale"]
    assert float(np.ravel(sc)[0]) > 0


def test_a_second_run_starts_from_the_mode_file_and_its_hessian(tmp_path):
    """``mc6_f``: ``mode_compute=6`` with ``mode_file`` (the file the first run wrote under the same name): ``hh`` of the file
    is the Initial_Hessian, so ``InitialCovarianceMatrix='previous'`` is allowed (and the default); the steady state is
    that of the file's values, read before the run overwrites the file."""
    _check(_run(tmp_path, "mc6_f"), "mc6_f")


def test_the_scale_tuned_by_mode_compute_6_is_the_samplers(tmp_path):
    """``mc6_g``: ``mh_replic=20`` straight after ``mode_compute=6``: ``bayestopt_.jscale(:) = options_.mh_jscale = Scale``."""
    r = _run(tmp_path, "mc6_g")
    _check(r, "mc6_g")
    assert r._est_ctx["mc"].jscale == float(np.ravel(r.options_["mh_jscale"])[0])


def test_use_parallel_is_refused_not_ignored(tmp_path):
    for f in DATA.iterdir():
        if f.suffix in (".mod", ".inc") or f.name == "fsdat_simul.m":
            shutil.copy(f, tmp_path / f.name)
    text = (tmp_path / "mc6_a.mod").read_text().replace("'nclimb-mh', 20)", "'nclimb-mh', 20, 'UseParallel', true)")
    (tmp_path / "mc6_up.mod").write_text(text)
    with pytest.raises(Exception, match="UseParallel"):
        pydyn.dynare(str(tmp_path / "mc6_up.mod"))


# ------------------------------------------------------------------------------------------------ gmhmaxlik-restarts-from-initial-point
def test_corrected_gmhmaxlik_passes_the_previous_mode_and_mean_on():
    """Dynare restarts every pass from xinit and the initial mean; the corrected default starts pass i+1 from pass i's mode and
    mean.  One pass is the same in both modes (the bug needs NumberOfMh > 1)."""
    from pydyn import DynareBugWarning
    seed, hinit, scale0, bounds, optim = _SYN["c1"]                   # NumberOfMh = 2
    calls = []
    import pydyn.gmhmaxlik as G
    real = G.gmhmaxlik_core

    def spy(fun, x0, b, o, sc, info, mp, vc, rng):
        calls.append((np.array(x0), np.array(mp)))
        return real(fun, x0, b, o, sc, info, mp, vc, rng)
    G.gmhmaxlik_core = spy
    try:
        outs = {}
        for rep in (True, False):
            calls.clear()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                outs[rep] = gmhmaxlik(_obj, _X0, hinit, scale0, bounds, _PS, optim, OctaveRandom(seed), replicate_dynare_bugs=rep)
            msgs = [str(x.message) for x in w if issubclass(x.category, DynareBugWarning)]
            assert len(msgs) == 1 and "gmhmaxlik" in msgs[0] and ("REPRODUCING" in msgs[0]) == rep
            if rep:
                assert np.array_equal(calls[0][0], calls[1][0]) and np.array_equal(calls[0][1], calls[1][1])
                assert np.array_equal(calls[1][0], _X0)
            else:
                assert not np.array_equal(calls[1][0], _X0) and not np.array_equal(calls[1][1], _X0)
    finally:
        G.gmhmaxlik_core = real
    assert not np.array_equal(outs[True][0], outs[False][0])
    # a single pass is unaffected and silent
    one = dict(optim, NumberOfMh=1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a = gmhmaxlik(_obj, _X0, hinit, scale0, bounds, _PS, one, OctaveRandom(seed), replicate_dynare_bugs=False)
    b = gmhmaxlik(_obj, _X0, hinit, scale0, bounds, _PS, one, OctaveRandom(seed), replicate_dynare_bugs=True)
    assert all(np.array_equal(x, y) for x, y in zip(a[:3], b[:3]))
    assert not [x for x in w if issubclass(x.category, DynareBugWarning)]
