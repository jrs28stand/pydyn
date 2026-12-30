"""``optim=('UseParallel', true)`` in the posterior-mode search of ``estimation`` (``mode_compute`` 1, fmincon, and 3,
fminunc) and in ``osr`` (``opt_algo`` 1 and 3).

The finite-difference gradient of fmincon (``__dfdp__``) or fminunc (``__fdjac__``) is evaluated by forked worker processes; the numbers must be those of the serial run
bit for bit (oo_ is compared field by field).  Every other place where ``optim`` reaches an optimiser refuses a true value.
"""
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import estimation, _parallel
from pydyn.results import flatten

REF = Path(__file__).resolve().parent.parent / "reference"
pytestmark = pytest.mark.filterwarnings("ignore:statements not handled")


def _mod(tmp_path, name, estimation_stmt):
    d = tmp_path / name
    d.mkdir()
    shutil.copy(REF / "est_nk_data.m", d)
    text = (REF / "est_nk.mod").read_text()
    text = re.sub(r"@#if VARIANT == 0\nestimation\(.*?\);", lambda m: "@#if VARIANT == 0\n" + estimation_stmt, text, flags=re.S)
    (d / "nk.mod").write_text(text)
    return d / "nk.mod"


def _run(path, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(path, *args, **kw)


def _same(a, b):
    fa, fb = flatten(a.oo_), flatten(b.oo_)
    del fa["time"], fb["time"]                                                    # wall-clock seconds
    assert fa.keys() == fb.keys() and len(fa) > 20
    for k in fa:
        try:
            x, y = np.asarray(fa[k]), np.asarray(fb[k])
            if x.dtype.kind not in "fcib" or y.dtype.kind not in "fcib":
                raise TypeError
        except (TypeError, ValueError):
            assert repr(fa[k]) == repr(fb[k]), k
            continue
        assert x.shape == y.shape and np.array_equal(x, y, equal_nan=True), k       # bit for bit (the sign of zero aside)


@pytest.fixture
def seen(monkeypatch):
    """The _ParallelGradient objects of a run (what each did)."""
    infos = []
    orig = estimation._ParallelGradient.__exit__

    def ex(self, *a):
        infos.append(dict(self.info))
        return orig(self, *a)
    monkeypatch.setattr(estimation._ParallelGradient, "__exit__", ex)
    return infos


@pytest.mark.parametrize("extra", ["", ", 'Algorithm', 'lm_feasible'", ", 'FinDiffType', 'central'"])
def test_fmincon_parallel_is_serial_bit_for_bit(tmp_path, seen, extra):
    p = _mod(tmp_path, "a", "estimation(datafile=est_nk_data, mode_compute=1, optim=('UseParallel', @{PAR}, 'MaxIter', 6%s), "
                            "mh_replic=0, nodisplay);" % extra)
    serial = _run(p, "-DPAR=false")
    assert seen[-1]["evaluations"] == 0 and not seen[-1]["requested"]
    par = _run(p, "-DPAR=true")
    assert seen[-1]["requested"] and seen[-1]["evaluations"] > 20 and seen[-1]["workers"] >= 1
    if _parallel.cpu_count() > 1:
        assert seen[-1]["workers"] > 1 and seen[-1]["serial_reason"] is None
    _same(serial, par)
    o = par.oo_["posterior"]["optimization"]
    assert np.isfinite(float(np.ravel(o["log_density"])[0])) and np.size(o["mode"]) > 5
    assert "Variance" in o and np.size(o["Variance"]) > 25            # the Hessian-based variance


@pytest.mark.parametrize("extra", ["", ", 'FinDiffType', 'central'"])
def test_fminunc_parallel_is_serial_bit_for_bit(tmp_path, seen, extra):
    p = _mod(tmp_path, "u", "estimation(datafile=est_nk_data, mode_compute=3, optim=('UseParallel', @{PAR}, 'MaxIter', 20%s), "
                            "mh_replic=0, nodisplay);" % extra)
    serial = _run(p, "-DPAR=false")
    assert seen[-1]["evaluations"] == 0 and not seen[-1]["requested"]
    par = _run(p, "-DPAR=true")
    assert seen[-1]["requested"] and seen[-1]["evaluations"] > 100 and seen[-1]["batches"] >= 10
    if _parallel.cpu_count() > 1:
        assert seen[-1]["workers"] > 1 and seen[-1]["serial_reason"] is None
    _same(serial, par)
    o = par.oo_["posterior"]["optimization"]
    assert np.isfinite(float(np.ravel(o["log_density"])[0])) and "Variance" in o


def test_fminunc_order_dependent_objective_is_evaluated_serially_with_a_note(tmp_path, seen):
    p = _mod(tmp_path, "ul", "estimation(datafile=est_nk_data, mode_compute=3, lyapunov=fixed_point, "
                             "optim=('UseParallel', @{PAR}, 'MaxIter', 8), mh_replic=0, nodisplay);")
    serial = _run(p, "-DPAR=false")
    with pytest.warns(_parallel.ParallelFallbackWarning, match="lyapunov_symm.m"):
        par = pydyn.dynare(p, "-DPAR=true", parallel_workers=2)
    assert seen[-1]["evaluations"] == 0 and "lyapunov" in seen[-1]["serial_reason"]
    _same(serial, par)


def test_fdjac_batch_is_the_loop():
    from pydyn.fminunc import fdjac
    calls = []

    def fcn(v):
        return float(np.sin(v).sum() + v @ v)

    def batch(points):
        calls.append(len(points))
        return [fcn(q) for q in points]
    x = np.array([0.3, -1.2, 0.0, 4.0])
    for cdif in (False, True):
        g0 = fdjac(fcn, x, fcn(x), np.ones(4), cdif)
        g1 = fdjac(fcn, x, fcn(x), np.ones(4), cdif, batch=batch)
        assert np.array_equal(g0, g1) and calls[-1] == (8 if cdif else 4)


@pytest.mark.parametrize("val", ["1", "0", "true", "false"])
def test_value_forms_are_accepted(tmp_path, val):
    p = _mod(tmp_path, "v" + val, "estimation(datafile=est_nk_data, mode_compute=1, optim=('UseParallel', %s, 'MaxIter', 2), "
                                  "mh_replic=0, nodisplay);" % val)
    _run(p)


@pytest.mark.parametrize("val", ["'true'", "2", "-1"])
def test_invalid_values_are_errors(tmp_path, val):
    p = _mod(tmp_path, "i", "estimation(datafile=est_nk_data, mode_compute=1, optim=('UseParallel', %s), mh_replic=0, nodisplay);" % val)
    with pytest.raises(pydyn.results.ResultsError, match="invalid value .* for the option 'UseParallel'"):
        _run(p)


def test_one_worker_and_no_processes_run_serially(tmp_path, seen, monkeypatch):
    p = _mod(tmp_path, "s", "estimation(datafile=est_nk_data, mode_compute=1, optim=('UseParallel', @{PAR}, 'MaxIter', 4), "
                            "mh_replic=0, nodisplay);")
    serial = _run(p, "-DPAR=false")
    one = _run(p, "-DPAR=true", parallel_workers=1)
    assert seen[-1]["serial_reason"] == "one worker" and seen[-1]["evaluations"] == 0
    _same(serial, one)
    monkeypatch.setenv("PYDYN_PARALLEL", "0")
    with pytest.warns(_parallel.ParallelFallbackWarning, match="not available"):
        off = pydyn.dynare(p, "-DPAR=true", parallel_workers=2)
    _same(serial, off)


def test_order_dependent_objective_is_evaluated_serially_with_a_note(tmp_path, seen):
    p = _mod(tmp_path, "l", "estimation(datafile=est_nk_data, mode_compute=1, lyapunov=fixed_point, "
                            "optim=('UseParallel', @{PAR}, 'MaxIter', 3), mh_replic=0, nodisplay);")
    serial = _run(p, "-DPAR=false")
    with pytest.warns(_parallel.ParallelFallbackWarning, match="lyapunov_symm.m"):
        par = pydyn.dynare(p, "-DPAR=true", parallel_workers=2)
    assert seen[-1]["evaluations"] == 0 and "lyapunov" in seen[-1]["serial_reason"]
    _same(serial, par)


def test_a_worker_failure_falls_back_to_serial(monkeypatch):
    class Est:
        n = 3
        parallel_workers = 2
        _pg_size = 3

        def _parallel_blocker(self):
            return None

        def _pg_eval(self, th):
            return float(np.sum(np.asarray(th) ** 2)), None

        def _pg_absorb(self, states):
            pass
    nfev = [0]
    pts = [np.arange(3.0) + i for i in range(5)]
    est = Est()
    with estimation._ParallelGradient(est, True, nfev) as pg:
        assert pg.batch(pts) == [float(np.sum(p ** 2)) for p in pts]
        import os, signal
        for pid in list(pg.pool._ex._processes):
            os.kill(pid, signal.SIGKILL)
        with pytest.warns(_parallel.ParallelFallbackWarning, match="failed"):
            assert pg.batch(pts) == [float(np.sum(p ** 2)) for p in pts]
    assert nfev[0] == 10


# ------------------------------------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize("mc", [4, 5, 7, 8, 9, 10, 101])
def test_other_optimisers_of_estimation_refuse(tmp_path, mc):
    p = _mod(tmp_path, f"r{mc}", "estimation(datafile=est_nk_data, mode_compute=%d, optim=('UseParallel', true, 'MaxIter', 2), "
                                 "mh_replic=0, nodisplay);" % mc)
    with pytest.raises(pydyn.results.ResultsError, match=r"'UseParallel' is not an option of mode_compute=%d" % mc):
        _run(p)


def test_false_is_accepted_where_it_is_not_honoured(tmp_path):
    p = _mod(tmp_path, "f", "estimation(datafile=est_nk_data, mode_compute=4, optim=('UseParallel', false, 'MaxIter', 2), "
                            "mh_replic=0, nodisplay);")
    _run(p)


def test_other_commands_refuse():
    from pydyn.estimation import refuse_use_parallel, EstimationError
    refuse_use_parallel({"UseParallel": False}, "x")
    refuse_use_parallel("'MaxIter',3", "x")
    with pytest.raises(EstimationError, match="osr: optim 'UseParallel' is not supported here"):
        refuse_use_parallel({"useparallel": True}, "osr")
    # pac.estimate.nls
    from pydyn import pac_estimate as pe
    with pytest.raises(pe.PacEstimateUnsupported, match="pac.estimate.nls: optim 'UseParallel'"):
        pe.opt4nls(["UseParallel", True])
    # the tailored random-block sampler's block optimiser
    from pydyn import samplers

    class E:
        options = {"optim": "", "gradient_method": 2, "gradient_epsilon": 1e-6}
    with pytest.raises(samplers.SamplerError, match="tailored_random_block"):
        samplers._tarb_optimizer(E(), {"mode_compute": 4, "optim_opt": "'UseParallel',true"})


# ------------------------------------------------------------------------------------------------------------------- osr
def _osr_model(tmp_path, mod):
    shutil.copy(REF / f"{mod}.mod", tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(tmp_path / f"{mod}.mod"))


def test_osr_fmincon_parallel_is_serial_bit_for_bit(tmp_path, monkeypatch):
    from pydyn import optimal_policy as op
    infos = []
    orig = estimation._ParallelGradient.__exit__
    monkeypatch.setattr(estimation._ParallelGradient, "__exit__", lambda self, *a: (infos.append(dict(self.info)), orig(self, *a))[1])
    m = _osr_model(tmp_path, "pol_osr")
    x0 = m.params.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = op.osr(m, opt_algo=1, optim_opt={"MaxIter": 4})
        m.params[:] = x0
        b = op.osr(m, opt_algo=1, optim_opt={"MaxIter": 4, "UseParallel": True})
        m.params[:] = x0
        c = op.osr(m, opt_algo=1, optim_opt={"MaxIter": 4, "UseParallel": "false"})
    assert infos[1]["evaluations"] > 10 and infos[0]["evaluations"] == 0 and infos[2]["evaluations"] == 0
    for r in (b, c):
        assert np.array_equal(a.x, r.x) and a.objective_function == r.objective_function
        assert (a.iterations, a.func_count, a.exitflag) == (r.iterations, r.func_count, r.exitflag)


def test_osr_fminunc_parallel_is_serial_bit_for_bit(tmp_path, monkeypatch):
    from pydyn import optimal_policy as op
    infos = []
    orig = estimation._ParallelGradient.__exit__
    monkeypatch.setattr(estimation._ParallelGradient, "__exit__", lambda self, *a: (infos.append(dict(self.info)), orig(self, *a))[1])
    m = _osr_model(tmp_path, "pol_osr")
    x0 = m.params.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = op.osr(m, opt_algo=3, optim_opt={"MaxIter": 4})
        m.params[:] = x0
        b = op.osr(m, opt_algo=3, optim_opt={"MaxIter": 4, "UseParallel": True})
    assert infos[1]["evaluations"] >= 4 and infos[0]["evaluations"] == 0
    assert np.array_equal(a.x, b.x) and a.objective_function == b.objective_function
    assert (a.iterations, a.func_count, a.exitflag) == (b.iterations, b.func_count, b.exitflag)


def test_osr_refuses_use_parallel_for_the_other_optimisers(tmp_path):
    from pydyn import optimal_policy as op
    m = _osr_model(tmp_path, "pol_osr")
    for algo in (None, 7, 8, 9):
        with pytest.raises(op.OSRError, match=r"osr: optim 'UseParallel' is not an option of opt_algo="):
            op.osr(m, opt_algo=algo, optim_opt={"UseParallel": True})
    with pytest.raises(op.OSRError, match="invalid value"):
        op.osr(m, opt_algo=1, optim_opt={"UseParallel": 3})


def test_osr_with_planner_objective_is_serial_with_a_note(tmp_path):
    from pydyn import optimal_policy as op
    m = _osr_model(tmp_path, "pol_osr_planner")
    x0 = m.params.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = op.osr(m, opt_algo=1, optim_opt={"MaxIter": 2})
        m.params[:] = x0
    with pytest.warns(_parallel.ParallelFallbackWarning, match="osr: optim 'UseParallel'.*planner"):
        b = op.osr(m, opt_algo=1, optim_opt={"MaxIter": 2, "UseParallel": True})
    assert np.array_equal(a.x, b.x) and a.objective_function == b.objective_function
