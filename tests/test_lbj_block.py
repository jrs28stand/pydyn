"""``stack_solve_algo`` 1 and 6 (``sim1_lbj.m``) and the block decomposition (``solve_block_decomposed_problem.m``): ``pydyn/lbj.py``,
``pydyn/block_decomposed.py``, and the Octave-exact sparse ``\\`` they rely on (``reflapack.sparse_mldivide``).

The reference numbers are from Dynare 7.2 under Octave 8.4 (``tests/data/lbj_block_octave.npz``): ``tests/deterministic_simulations/lbj/rbc.mod``,
``ramst_pf_controlled_paths_lbj.mod`` and ``tests/block_bytecode/ls2003.mod`` with every combination of ``block`` and ``bytecode``.
In Octave mode (Octave's BLAS, LAPACK and UMFPACK calls, ``reflapack``) the paths are equal bit for bit."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import pydyn
from pydyn import bytecode as bc
from pydyn import reflapack
from pydyn.matlab import farr

DATA = Path(__file__).resolve().parent / "data"
REF = np.load(DATA / "lbj_block_octave.npz")
needs_exact = pytest.mark.skipif(not reflapack.available(), reason="Octave mode (reference BLAS/LAPACK) is not available")
needs_bytecode = pytest.mark.skipif(not bc.available(), reason="the bytecode MEX file is not built into libpydyn_korder.so")


@pytest.fixture
def octave_mode():
    prev = reflapack.set_exact(True)
    yield
    reflapack.set_exact(prev)


def run(tmp_path, name, files, text=None):
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    for f in files:
        shutil.copy(DATA / f, d / f)
    if text is not None:
        (d / f"{name}.mod").write_text(text)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(d / f"{name}.mod", replicate_dynare_bugs=True)
    return r, [str(x.message) for x in w]


def ls_text(block, byt, ssa):
    return (f'@#define block = {block}\n@#define bytecode = {byt}\n@#define use_dll = 0\n@#define solve_algo = 2\n'
            f'@#define stack_solve_algo = {ssa}\n@#define preconditioner = ""\n@#include "block_ls2003.mod"\n')


def endo(r):
    return np.asarray(farr(r.oo_["endo_simul"]), float)


# ----------------------------------------------------------------------------------------------- sim1_lbj
@needs_exact
def test_sim1_lbj_equals_octave_for_algos_1_and_6(tmp_path, octave_mode):
    r, w = run(tmp_path, "lbj_rbc", ["lbj_rbc.mod"])
    b = r.I.base.vars
    for k, ref in (("y1", "rbc_y1"), ("y6", "rbc_y6")):
        assert np.array_equal(np.asarray(farr(b[k]), float), REF[ref])
    assert float(np.asarray(farr(b["it1"])).ravel()[0]) == REF["rbc_it1"][0] == 5
    assert float(np.asarray(farr(b["err1"])).ravel()[0]) == REF["rbc_err1"][0]
    assert not any(f"stack_solve_algo={a}:" in m for m in w for a in (1, 6))    # 1 and 6 are honoured, not substituted


@needs_exact
def test_sim1_lbj_with_controlled_paths_equals_octave(tmp_path, octave_mode):
    r, _ = run(tmp_path, "lbj_controlled_paths", ["lbj_controlled_paths.mod", "lbj_controlled_paths_common.inc"])
    b = r.I.base.vars
    assert np.array_equal(np.asarray(farr(b["yl"]), float), REF["cp_yl"])
    assert np.array_equal(np.asarray(farr(b["xl"]), float), REF["cp_xl"])         # the endogenized exogenous variables
    assert float(np.asarray(farr(b["itl"])).ravel()[0]) == REF["cp_itl"][0]


@pytest.mark.parametrize("ssa", [1, 6])
@pytest.mark.parametrize("byt", [0, pytest.param(1, marks=needs_bytecode)])
@needs_exact
def test_sim1_lbj_ls2003_equals_octave(tmp_path, octave_mode, byt, ssa):
    """Without block: the model's own functions (bytecode 0) or the MEX file's ``evaluate`` (bytecode 1)."""
    r, _ = run(tmp_path, "ls", ["block_ls2003.mod"], ls_text(0, byt, ssa))
    assert np.array_equal(endo(r), REF[f"ls_b0y{byt}s{ssa}_y"])


@pytest.mark.parametrize("ssa", [1, 6])
@needs_exact
def test_sim1_lbj_numpy_path_is_close(tmp_path, ssa):
    prev = reflapack.set_exact(False)
    try:
        r, _ = run(tmp_path, "ls", ["block_ls2003.mod"], ls_text(0, 0, ssa))
    finally:
        reflapack.set_exact(prev)
    assert np.abs(endo(r) - REF[f"ls_b0y0s{ssa}_y"]).max() < 1e-9


def test_linear_approximation_needs_stack_solve_algo_0_or_7(tmp_path):
    txt = (DATA / "lbj_rbc.mod").read_text().split("perfect_foresight_setup")[0] + \
        "perfect_foresight_setup(periods=50);\nperfect_foresight_solver(linear_approximation, stack_solve_algo=1);\n"
    with pytest.raises(Exception, match="linear_approximation is only available with stack_solve_algo"):
        run(tmp_path, "m", [], txt)


# ------------------------------------------------------------------------------------ solve_block_decomposed_problem
@pytest.mark.parametrize("ssa", [0, 1, 4, 6])
@needs_exact
def test_block_decomposed_problem_equals_octave(tmp_path, octave_mode, ssa):
    """Every block type of ls2003 (evaluate, solve one boundary, two boundaries: LBJ for 1 and 6, stacked for 0 and 4)."""
    r, w = run(tmp_path, "ls", ["block_ls2003.mod"], ls_text(1, 0, ssa))
    assert np.array_equal(endo(r), REF[f"ls_b1y0s{ssa}_y"])
    err = float(np.asarray(farr(r.oo_["deterministic_simulation"]["error"])).ravel()[0])
    assert err == REF[f"ls_b1y0s{ssa}_err"][0]               # the largest error of the blocks, as in Dynare
    assert not any("one solver" in m for m in w)             # every one of these is honoured


@pytest.mark.parametrize("ssa", [1, 6])
@needs_exact
@needs_bytecode
def test_block_with_bytecode_and_lbj_equals_octave(tmp_path, octave_mode, ssa, monkeypatch):
    """Dynare runs solve_block_decomposed_problem.m with the MEX file's block evaluations (``bytecode_wrapper``)."""
    from pydyn import korder
    calls = []
    orig = korder.mex_call
    monkeypatch.setattr(korder, "mex_call", lambda name, nlhs, *a, **k: (calls.append([x for x in a if isinstance(x, str)]),
                                                                       orig(name, nlhs, *a, **k))[1])
    r, _ = run(tmp_path, "ls", ["block_ls2003.mod"], ls_text(1, 1, ssa))
    assert np.array_equal(endo(r), REF[f"ls_b1y1s{ssa}_y"])
    assert any(c[:3] == ["evaluate", "dynamic", "block_decomposed"] for c in calls)
    assert not any(c[:2] == ["dynamic", "block_decomposed"] for c in calls)           # not the MEX file's own block solver


def test_block_stack_solve_algo_2_runs_the_gmres_port_inside_the_blocks(tmp_path):
    """stack_solve_algo 2 and 3 in a block model: solve_one_boundary.m / solve_two_boundaries_stacked.m's lin_solve, with the ported GMRES and
    BiCGStab (pydyn.krylov through pydyn.iter_solve; the factors are SuperLU's, said so in a warning)."""
    r, w = run(tmp_path, "ls", ["block_ls2003.mod"], ls_text(1, 0, 2))
    assert any("Octave's GMRES (ported)" in m for m in w)
    assert not any("one solver" in m for m in w)
    assert np.abs(endo(r) - REF["ls_b1y0s1_y"]).max() < 1e-4


def test_block_option_is_refused_with_linear_approximation(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "block_ls2003.mod").write_text((DATA / "block_ls2003.mod").read_text().replace("no_homotopy,", "no_homotopy, linear_approximation,"))
    (d / "m.mod").write_text(ls_text(1, 0, 0))
    with pytest.raises(Exception, match="linear_approximation is not available with the block option"):
        pydyn.dynare(d / "m.mod", replicate_dynare_bugs=True)


# ----------------------------------------------------------------------------------------------- Octave's sparse ``\``
@needs_exact
def test_sparse_backslash_equals_octave():
    """diagonal, triangular, tridiagonal and banded (LAPACK) and UMFPACK solves, on matrices whose class Octave's ``matrix_type`` gave."""
    d = np.load(DATA / "octave_sparse_solve.npz")
    prev = reflapack.set_exact(True)
    try:
        kinds = set()
        for i in range(int(d["n"][0])):
            n = len(d[f"b{i}"])
            A = sparse.csc_matrix((d[f"d{i}"], d[f"i{i}"], d[f"p{i}"]), shape=(n, n))
            t = str(d[f"t{i}"])
            assert reflapack.sparse_type(A)[0] == t
            x = reflapack.sparse_mldivide(A, d[f"b{i}"])
            assert np.array_equal(x, d[f"x{i}"]), (i, t)
            kinds.add(t)
        assert {"diagonal", "upper", "lower", "tridiagonal", "banded", "full"} <= kinds
    finally:
        reflapack.set_exact(prev)


def test_power_is_the_c_library_s():
    """``.^`` in the interpreter: numpy's ``power`` ufunc differs from Octave's pow (the C library's) in the last bit for 1 argument in 20."""
    from pydyn.matlab import power
    d = np.load(DATA / "octave_pow_inputs.npz")
    assert np.array_equal(np.asarray(power(d["x"], d["p"])).ravel(), d["v"])
    assert all(power(np.float64(x), np.float64(p)) == v for x, p, v in zip(d["x"][:300], d["p"][:300], d["v"][:300]))


# ------------------------------------------------------------------------------------ markowitz / minimal_solving_periods
OPT = np.load(DATA / "bytecode_options_octave.npz")


@pytest.mark.parametrize("block,key,opts", [
    (1, "blk_d", ""), (1, "blk_m2", "markowitz=20,"), (1, "blk_mp", "markowitz=3, minimal_solving_periods=5,"),
    (1, "blk_p2", "minimal_solving_periods=18,"),
    (0, "noblk_d", ""), (0, "noblk_m1", "markowitz=0.0001,"), (0, "noblk_m2", "markowitz=20,"),
    (0, "noblk_p1", "minimal_solving_periods=1,")])
@needs_exact
@needs_bytecode
def test_bytecode_markowitz_and_minimal_solving_periods_equal_octave(tmp_path, octave_mode, block, key, opts):
    """Dynare 7.2 under Octave: for ls2003 with the bytecode option none of these values changes a single bit of the path (they are
    options of the MEX file's own solvers, which are not the ones that run here); pydyn forwards them and reproduces the path."""
    txt = (DATA / "block_ls2003.mod").read_text().replace("perfect_foresight_solver(no_homotopy,",
                                                           f"perfect_foresight_solver(no_homotopy, {opts}")
    d = tmp_path / "ls_opt"
    d.mkdir()
    (d / "body.mod").write_text(txt)
    head = (f'@#define block = {block}\n@#define bytecode = 1\n@#define use_dll = 0\n@#define solve_algo = 2\n'
            f'@#define stack_solve_algo = 0\n@#define preconditioner = ""\n@#include "body.mod"\n')
    r, w = run(tmp_path, "ls_opt", [], head)
    assert np.array_equal(endo(r), OPT[key])


# --------------------------------------------------------------------------------------- solve_algo with the bytecode option
SS = np.load(DATA / "bytecode_static_solvers_octave.npz")


@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("algo", [1, 2, 4, 9, 12, 13, 14])
@needs_exact
@needs_bytecode
def test_bytecode_steady_state_solve_algos_equal_octave(tmp_path, octave_mode, block, algo):
    """``steady(solve_algo=...)`` of a model with the bytecode option from a far initval (rbc_det5), with and without ``block``:
    dynare_solve of the MEX file's residual and Jacobian (1, 2, 4, 9, 12, 13, 14: solve1, the Newton blocks, trust_region.m and the
    block trust region MEX), the steady state equal to Octave's bit for bit."""
    txt = (DATA / "bytecode_static_solvers.mod").read_text().replace('@#define blk = ""', '@#define blk = "block,"' if block else '@#define blk = ""') \
        .replace("@#define algo = 13", f"@#define algo = {algo}")
    r, w = run(tmp_path, "ss", [], txt)
    ys = np.asarray(farr(r.oo_["steady_state"]), float).ravel()
    assert np.array_equal(ys, SS[f"b{block}_a{algo}"])


MK = np.load(DATA / "bytecode_static_markowitz_octave.npz")


@pytest.mark.parametrize("how,key", [("default", "default"), ("option", "hi"), ("options_", "hi")])
@needs_exact
@needs_bytecode
def test_markowitz_of_the_static_solver_equals_octave(tmp_path, octave_mode, how, key):
    """``steady(solve_algo=5, markowitz=50)`` and ``options_.markowitz = 50;`` change the MEX file's static Newton path (by 1.2e-13
    here, in Octave and in pydyn alike); the default and the two ways of setting 50 are bit-equal to Octave 8.4."""
    txt = (DATA / "bytecode_static_markowitz.mod").read_text()
    if how == "option":
        txt = txt.replace('@#define opt = ""', '@#define opt = ", markowitz=50"')
    elif how == "options_":
        txt = txt.replace('@#define pre = ""', '@#define pre = "options_.markowitz=50;"')
    r, w = run(tmp_path, "mk", [], txt)
    assert np.array_equal(np.asarray(farr(r.oo_["steady_state"]), float).ravel(), MK[key])
    assert not np.array_equal(MK["default"], MK["hi"])         # the value matters


SM = np.load(DATA / "bytecode_steady_markowitz_octave.npz")


@pytest.mark.parametrize("block,smk,key", [(0, 50, "b0"), (1, 50, "b1"), (0, 0.0001, "b0lo")])
@needs_exact
@needs_bytecode
def test_steady_markowitz_of_the_terminal_steady_state_equals_octave(tmp_path, octave_mode, block, smk, key):
    """``steady_markowitz`` is options_.markowitz for the terminal steady state of an endval block (``steady_solve_algo=5``, the MEX file's
    static solver).  In Dynare 7.2 under Octave neither 50 nor 0.0001 changes a bit of this path (rbc_det5, 40 periods, endval 1.15 times
    the steady state); pydyn reproduces it bit for bit."""
    txt = (DATA / "bytecode_steady_markowitz.mod").read_text().replace('@#define smk = 50', f'@#define smk = {smk}')
    if block:
        txt = txt.replace('@#define blk = ""', '@#define blk = "block,"')
    r, w = run(tmp_path, "smk", [], txt)
    assert np.array_equal(np.asarray(farr(r.oo_["endo_simul"]), float), SM[key])
