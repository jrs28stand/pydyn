# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""The ``prior`` command solves each draw once (results_prior.SharedRules, Estimation.solution_and_rules): bit for bit what three
solutions per draw gave, in the files, in ``oo_`` and in what is printed; and nothing is shared once an option or a parameter has changed."""
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import _ckernel, estimation, reflapack, replay, results_prior
from pydyn.perturbation import first_order
from pydyn.steady import steady_state

ROOT = Path(__file__).resolve().parent.parent
REF = Path(os.environ.get("PYDYN_REF", str(ROOT / "reference")))
pytestmark = pytest.mark.filterwarnings("ignore")

MOD = """var y x r{EXTRA};
varexo e u;
parameters rho phi sig kap;
rho = 0.7; phi = 1.5; sig = 1; kap = 0.1;
model;
  x = x(+1) - sig*(r - y(+1)) + u;
  y = 0.99*y(+1) + kap*x;
  r = phi*y + rho*r(-1) + e;
{EQ}end;
shocks; var e; stderr 0.1; var u; stderr 0.2; end;
{STEADY}
varobs y r;
estimated_params;
  rho, beta_pdf, 0.5, 0.2;
  phi, normal_pdf, 1.1, 0.5;
  kap, gamma_pdf, 0.2, 0.1;
  stderr e, inv_gamma_pdf, 0.1, 2;
end;
options_.prior_mc = 120;
{CMD}
"""


def bits(a, b, where=""):
    if isinstance(a, dict):
        assert list(a) == list(b), where
        for k in a:
            if f"{where}.{k}" != "oo_.time":                                     # wall-clock seconds
                bits(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, np.ndarray) and a.dtype == object:
        assert a.shape == b.shape, where
        for i, (x, y) in enumerate(zip(a.ravel(), b.ravel())):
            bits(x, y, f"{where}[{i}]")
    elif isinstance(a, np.ndarray):
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), where
    elif isinstance(a, float):
        assert np.float64(a).tobytes() == np.float64(b).tobytes(), where
    elif isinstance(a, (int, str, bool, np.generic, type(None))):
        assert a == b, where


def run(folder, text, capsys, share, monkeypatch, **kw):
    """(files without their time stamps, oo_, printed text, warnings, number of first-order solutions)"""
    folder.mkdir()
    (folder / "m.mod").write_text(text)
    count = [0]
    with monkeypatch.context() as mp:
        if not share:
            mp.setattr(results_prior.SharedRules, "make_config", staticmethod(lambda est: None))
        for mod, name in ((estimation, "solve_linear_re"), (estimation, "solve_first_order_octave"),
                          (__import__("pydyn.perturbation", fromlist=["x"]), "solve_linear_re"), (_ckernel, "quick_solution")):
            old = getattr(mod, name)

            def counted(*a, _old=old, **k):
                count[0] += 1
                return _old(*a, **k)
            mp.setattr(mod, name, counted)
        replay.seed(3)
        capsys.readouterr()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = pydyn.dynare(folder / "m.mod", **kw)
    files = {str(p.relative_to(folder)): p.read_bytes()[128:] for p in sorted(folder.rglob("*.mat")) if "prior" in p.parts}
    return files, res.oo_, capsys.readouterr().out.replace(str(folder), ""), sorted({str(x.message) for x in w}), count[0]


CASES = {
    "both": "prior simulate moments(distribution) irfs(distribution);",
    "irfs": "prior irfs(distribution);",
    "between": "prior simulate optimize moments moments(distribution);",
    "changed": "prior moments(distribution);\nphi = 3; options_.qz_criterium = 1.1; set_param_value('sig', 0.5);\n"
               "prior moments(distribution) irfs(distribution);",
    "loglinear": "prior moments(distribution) irfs(distribution);",
}


@pytest.mark.parametrize("mode", [False, True], ids=["default", "octave"])
@pytest.mark.parametrize("case", list(CASES))
def test_a_run_is_the_same(tmp_path, capsys, monkeypatch, case, mode):
    if mode and not reflapack.available():
        pytest.skip("no reference BLAS/LAPACK")
    log = case == "loglinear"
    text = (MOD.replace("{EXTRA}", " z" if log else "").replace("{EQ}", "  z = 2*exp(x)*z(-1)^0.5;\n" if log else "")
            .replace("{STEADY}", "initval; z = 4; end; steady;" if log else "").replace("{CMD}", CASES[case]))
    kw = dict(octave_exact=mode)
    a = run(tmp_path / "a", text, capsys, True, monkeypatch, **kw)
    b = run(tmp_path / "b", text, capsys, False, monkeypatch, **kw)
    assert a[0].keys() == b[0].keys() and a[0]
    for k in a[0]:
        assert a[0][k] == b[0][k], k
    bits(a[1], b[1], "oo_")
    assert a[2] == b[2]
    assert a[3] == b[3]
    assert a[4] < 0.75 * b[4]


@pytest.fixture(scope="module", params=[("est_schorfheide", "-DVARIANT=0"), ("est_nk", "-DVARIANT=0"), ("est_ur", "-DVARIANT=0"),
                                        ("smp_schorfheide", "-DCASE=11")], ids=lambda p: p[0])
def est(request, tmp_path_factory):
    d = tmp_path_factory.mktemp("shared")
    for f in REF.iterdir():
        if f.name.startswith(("est_", "smp_", "post_")) and f.suffix in (".mod", ".m", ".csv", ".mat"):
            shutil.copy(f, d)
    return estimation.Estimation(pydyn.Model(pydyn.run_preprocessor(d / f"{request.param[0]}.mod", extra_args=(request.param[1],))))


@pytest.mark.parametrize("mode", [False, True], ids=["default", "octave"])
def test_one_solution_serves_both(est, mode):
    if mode and not reflapack.available():
        pytest.skip("no reference BLAS/LAPACK")
    rng = np.random.default_rng(5)
    o = est.options
    used = failed = 0
    with reflapack.octave_exact(mode), np.errstate(all="ignore"):
        for i in range(150):
            x = est.x0 * (1 + rng.choice([1e-3, 0.05, 0.4]) * rng.normal(size=est.n))
            if i % 10 == 9:
                x[rng.integers(est.n)] = 0.0                    # a coefficient that vanishes: another structure of the Jacobian
            est._solve_cache.clear(), est._ss_cache.clear()
            try:
                old = est.solve(x)
            except Exception as exc:  # noqa: BLE001
                old = type(exc), str(exc), getattr(exc, "info", None)
            est._solve_cache.clear(), est._ss_cache.clear()
            try:
                sol = est.solution_and_rules(x)
                new = est.solve(x)
            except Exception as exc:  # noqa: BLE001
                assert repr((type(exc), str(exc), getattr(exc, "info", None))) == repr(old)
                failed += 1
                continue
            for p, q in zip(old, new):
                assert p.tobytes() == q.tobytes() and p.strides == q.strides
            if sol is None:
                continue
            used += 1
            p = est.calibration(x)["params"]
            ys, p = steady_state(est.model, p)
            ref = first_order(est.model, ys=ys, params=p, qz_criterium=o["qz_criterium"], loglinear=bool(o["loglinear"]))
            for f in ("ys", "G", "H", "order_var", "state_var", "eigenvalues", "jacobian", "params", "steady_state", "gx"):
                u, v = getattr(ref, f), getattr(sol, f)
                if u is None and v is None:                     # gx of a purely backward model in Octave mode
                    continue
                assert u.dtype == v.dtype and u.tobytes() == v.tobytes() and u.strides == v.strides, f
    assert used > 80


def test_a_lookup_needs_the_same_model_and_options(est, monkeypatch):
    shared = results_prior.SharedRules(est, est.options["qz_criterium"], est.options["loglinear"])
    assert shared.usable
    shared.put(est.x0, est.solution_and_rules(est.x0.copy()))
    a, b = shared.lookup(est)(est.x0), first_order(est.model, params=est.calibration(est.x0)["params"], qz_criterium=est.options["qz_criterium"],
                                                   loglinear=bool(est.options["loglinear"]))
    for f in ("ys", "G", "H", "ghx", "ghu", "params", "steady_state"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    assert shared.lookup(est)(est.x0 * 1.01) is None
    m = est.model
    old = m.params.copy()
    m.params[:] = old * 1.5
    assert shared.lookup(est) is None
    m.params[:] = old
    assert shared.lookup(est) is not None
    monkeypatch.setitem(est.options, "qz_criterium", 1.25)
    assert shared.lookup(est) is None
    monkeypatch.undo()
    m.matlab_options_log = [*getattr(m, "matlab_options_log", ()), (0, "qz_zero_threshold", 1e-3)]
    assert shared.lookup(est) is None
    # other options of the command than of the estimation: nothing is shared
    assert not results_prior.SharedRules(est, 1.3, est.options["loglinear"]).usable


def test_the_kept_solutions_are_bounded(tmp_path, capsys, monkeypatch):
    text = MOD.replace("{EXTRA}", "").replace("{EQ}", "").replace("{STEADY}", "").replace("{CMD}", CASES["both"])
    a = run(tmp_path / "a", text, capsys, True, monkeypatch)
    monkeypatch.setattr(results_prior, "SHARED_RULES_BYTES", 40_000)
    b = run(tmp_path / "b", text, capsys, True, monkeypatch)
    assert a[0] == b[0] and a[4] < b[4]


def test_bounds_follow_the_hyperparameters(est):
    import copy
    p = copy.copy(est.prior)
    for trunc in (1e-10, 0.0, 0.1):
        a = p.bounds(trunc)
        assert [v.tobytes() for v in a] == [v.tobytes() for v in p._bounds(trunc)]
        a[0][:] = 7                                             # the caller's own arrays
        assert [v.tobytes() for v in p.bounds(trunc)] == [v.tobytes() for v in p._bounds(trunc)]
    p.shape = np.full(len(p.shape), 5, int)
    assert [v.tobytes() for v in p.bounds(0.1)] == [v.tobytes() for v in p._bounds(0.1)]


@pytest.mark.parametrize("mode", [False, True], ids=["default", "octave"])
@pytest.mark.parametrize("case", ["prior_t", "prior_t2"])
def test_compute_moments_varendo_prior(tmp_path, capsys, monkeypatch, case, mode):
    """The .mod files of tests/test_prior_rf5.py (compute_moments_varendo('prior', ...)), with and without sharing."""
    if mode and not reflapack.available():
        pytest.skip("no reference BLAS/LAPACK")
    text = (REF / "prior" / f"{case}.mod").read_text()
    out, used = [], []
    real = results_prior.SharedRules.lookup
    for share in (True, False):
        with monkeypatch.context() as mp, replay.using(REF / "prior" / f"replay_{case}.txt"):
            mp.setattr(results_prior.SharedRules, "lookup", lambda s, est: used.append(real(s, est)) or used[-1])
            out.append(run(tmp_path / str(share), text, capsys, share, mp, octave_exact=mode))
    a, b = out
    assert a[0] == b[0] and a[0]
    bits(a[1], b[1], "oo_")
    assert a[2:4] == b[2:4] and a[4] < b[4]
    assert used and used[0] is not None
