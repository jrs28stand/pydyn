# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""The time-recursive block decomposition of solve_algo 12 and 14 (pydyn.blocks) and Dynare's solve1 (solve_algo 12), checked
against Dynare 7.2 run under Octave 8.4 (numbers in the comments come from Octave)."""
import textwrap

import numpy as np
import pytest

import pydyn
from pydyn import backward as bw
from pydyn import blocks
from pydyn.steady import _lnsrch1, _solve1, dynare_solve


def _f1(x):
    r = np.array([np.exp(x[0]) + x[1] - 3, x[0] ** 2 + x[1] ** 2 - 2, np.log(x[2]) - x[0] * x[1]])
    J = np.array([[np.exp(x[0]), 1, 0], [2 * x[0], 2 * x[1], 0], [-x[1], -x[0], 1 / x[2]]])
    return r, J


def _f2(x):
    return np.array([x[0] ** 2 - 1e-3 * x[1], x[1] - x[0]]), np.array([[2 * x[0], -1e-3], [-1, 1]])


#: [x, errorflag, errorcode] of solve1.m under Octave (tolf 1e-12, tolx 1e-5)
SOLVE1 = [
    (_f1, [0.5, 0.5, 1.2], 50, [0.52219785393552121, 1.314271433664346, 1.9863717276441171], False, 1),
    (_f1, [3, 3, 0.5], 50, [0.52219785393575091, 1.3142714336638746, 1.9863717276438944], False, 1),
    (_f2, [0, 0], 50, [0, 0], False, -1),
    (_f2, [0.3, 2], 50, [0.0010000000000013214, 0.0010000000000013214], False, 1),
    (_f1, [0.5, 0.5, 1.2], 3, [0.51003664929605019, 1.3659271794074381, 2.088886504946573], True, 2),     # maxit reached
]


@pytest.mark.parametrize("f,x0,maxit,xs,err,code", SOLVE1)
def test_solve1_against_octave(f, x0, maxit, xs, err, code):
    x, e, c = _solve1(f, x0, 1e-12, 1e-5, maxit)
    assert (bool(e), c) == (err, code)
    assert np.allclose(x, xs, rtol=2e-15, atol=1e-15)


def test_dynare_solve_algo_12_is_solve1():
    x, err, _ = dynare_solve(_f1, np.array([0.5, 0.5, 1.2]), 1e-12, 1e-5, 50, 12)
    assert not err and np.allclose(x, SOLVE1[0][3], rtol=2e-15)
    # a zero Jacobian: errorcode 5, no error; a non-finite direction: lnsrch1's error
    assert _solve1(lambda z: (np.array([1.0, 1.0]), np.zeros((2, 2))), [1.0, 1.0], 1e-12, 1e-5, 5)[1:] == (True, 5)
    with pytest.raises(Exception, match="Newton direction"):
        _lnsrch1(_f1, np.ones(3), 1.0, np.ones(3), np.array([np.inf, 0, 0]), 100.0, 1e-5)


def test_use_dll_is_removed_for_the_scratch_run():
    assert blocks._strip_use_dll("model(use_dll);\nx=1;\nend;") == "model;\nx=1;\nend;"
    assert blocks._strip_use_dll("model(linear, use_dll, no_static);") == "model(linear, no_static);"
    assert blocks._strip_use_dll("steady_state_model;\nmodel_diagnostics;") == "steady_state_model;\nmodel_diagnostics;"


def test_block_structure_parser():
    drv = textwrap.dedent("""\
        M_.block_structure.time_recursive = true;
        M_.block_structure.block(1).Simulation_Type = 1;
        M_.block_structure.block(1).endo_nbr = 10;
        M_.block_structure.block(1).mfs = 10;
        M_.block_structure.block(1).equation = [ 12 14 3];
        M_.block_structure.block(1).variable = [ 12 14 11];
        M_.block_structure.block(2).Simulation_Type = 6;
        M_.block_structure.block(2).endo_nbr = 2;
        M_.block_structure.block(2).mfs = 1;
        M_.block_structure.block(2).variable = [ 9 10];
        M_.block_structure.block(1).g1_sparse_rowval = int32([]);
        M_.block_structure.block(2).g1_sparse_rowval = int32([1 ]);
        M_.block_structure.block(2).g1_sparse_colptr = int32([1 2 ]);
        M_.block_structure.dyn_tmp_nbr = 5;
        """)
    s = blocks.parse_block_structure(drv)
    assert s["time_recursive"] and s["dyn_tmp_nbr"] == 5
    assert s["blocks"][2] == {"Simulation_Type": 6, "endo_nbr": 2, "mfs": 1, "variable": [9, 10], "g1_sparse_rowval": [1],
                              "g1_sparse_colptr": [1, 2]}
    assert s["blocks"][1]["g1_sparse_rowval"] == [] and s["blocks"][1]["variable"] == [12, 14, 11]


MOD = """
var x y z s t;
varexo ex ey ez es et;
model(use_dll);
x = 0.5*x(-1) + 0.2*log(y(-1)) + ex;
log(y) = 0.4*x(-1) + 0.5*log(y(-1)) + ey;
z = 0.3*z(-1) + 0.1*y + ez;
t = x + 2*log(y) + s + et;
s = 4*x(-1) + 3*t + es;
end;
initval;
x = 0.1; y = 1; z = 0.2; s = 0.1; t = 0.1;
end;
shocks;
var ex; periods 1; values 0.1;
var ey; periods 2; values 0.2;
var ez; periods 3; values 0.1;
var et; periods 4; values 0.1;
var es; periods 5; values 0.1;
end;
perfect_foresight_setup(periods = 20);
perfect_foresight_solver(solve_algo = 12);
e12 = oo_.endo_simul;
perfect_foresight_solver(solve_algo = 14);
e14 = oo_.endo_simul;
"""


def test_recursive_equations_are_evaluated_not_solved(tmp_path):
    """The recursive equation log(y) = ... holds to rounding (1e-15), not to dynatol.f = 1e-5, with both algorithms; the model
    folder is not written to by the scratch run of the preprocessor (no +<name> package); no polish remains in backward.py."""
    (tmp_path / "blk.mod").write_text(MOD)
    r = pydyn.dynare(tmp_path / "blk.mod")
    assert not (tmp_path / "+blk").exists()
    assert not hasattr(bw, "_polish_recursive")
    m = r.model
    for name in ("e12", "e14"):
        Y = np.asarray(r.vars[name], float)
        iy, ix = m.endo_names.index("y"), m.endo_names.index("x")
        res = np.log(Y[iy, 1:21]) - (0.4 * Y[ix, 0:20] + 0.5 * np.log(Y[iy, 0:20]))
        ey = np.zeros(20)
        ey[1] = 0.2
        assert np.max(np.abs(res - ey)) < 1e-14, name


def test_block_option_with_solve_algo_12_runs_as_dynare_does(tmp_path):
    """Dynare 7.2 under Octave runs this model with ``model(block)`` and ``solve_algo = 12`` (the block option makes the preprocessor's
    decomposition not time-recursive, so ``solve_block_decomposed_problem`` runs and solve_algo is not read): no error, and pydyn's path is
    the one of Octave, bit for bit in Octave mode.  (An earlier version of this test expected the refusal of setup_time_recursive_block_simul,
    which Dynare 7.2 does not raise here.)"""
    from pydyn import reflapack
    from pydyn.matlab import farr
    text = MOD.replace("model(use_dll);", "model(block);")
    (tmp_path / "blk2.mod").write_text(text)
    prev = reflapack.set_exact(True) if reflapack.available() else None
    try:
        r = pydyn.dynare(tmp_path / "blk2.mod", replicate_dynare_bugs=True)
    finally:
        if prev is not None:
            reflapack.set_exact(prev)
    ref = np.load(__import__("pathlib").Path(__file__).parent / "data" / "block_backward_solve_algo12_octave.npz")["e12"]
    y = np.asarray(farr(r.vars["e12"]), float)
    assert np.array_equal(y, ref) if prev is not None else np.allclose(y, ref, rtol=1e-9, atol=1e-12)


EXAMPLE2_BLOCK = """
var y, c, k, a, h, b;
varexo e, u;
parameters beta, rho, alpha, delta, theta, psi, tau;
alpha = 0.36; rho = 1; tau = 0; beta = 0.99; delta = 0.025; psi = 0; theta = 2.95;
model(block);
exp(c)*theta*exp(h)^(1+psi)=(1-alpha)*exp(y);
exp(k) = beta*(((exp(b)*exp(c))/(exp(b(+1))*exp(c(+1))))*(exp(b(+1))*alpha*exp(y(+1))+(1-delta)*exp(k)));
exp(y) = exp(a)*(exp(k(-1))^alpha)*(exp(h)^(1-alpha));
exp(k) = exp(b)*(exp(y)-exp(c))+(1-delta)*exp(k(-1));
a = rho*a(-1)+tau*b(-1) + e;
b = tau*a(-1)+rho*b(-1) + u;
end;
initval;
y = 0.1; c = -0.2; h = -1.2; k = 2.4; a = 0; b = 0; e = 0; u = 0;
end;
steady;
"""


def test_static_blocks_are_solved_one_after_the_other_as_dynare_does(tmp_path):
    """A continuum of steady states (a = a, b = b): Dynare solves the block of a and b first, where the initial values already
    solve it, then the rest with a = b = 0 (Octave: y = 0.0775944186620, c = -0.2186615489328, k = 2.4054683413541, h = -1.2318347861398)."""
    (tmp_path / "ex2.mod").write_text(EXAMPLE2_BLOCK)
    res = pydyn.dynare(tmp_path / "ex2.mod")
    ys = dict(zip(res.model.endo_names, res.oo_["steady_state"].ravel()))
    assert ys["a"] == 0 and ys["b"] == 0
    assert abs(ys["y"] - 0.07759441866205) < 1e-9 and abs(ys["k"] - 2.40546834135413) < 1e-9


def test_determinant_of_a_large_sparse_matrix_underflows_as_octave_does():
    from scipy import sparse
    from pydyn.block_decomposed import _det
    d = np.r_[np.full(400, 1e3), np.full(400, -1e-4)]          # the running product overflows first; det is 1e-400
    assert _det(sparse.diags(d, format="csc")) == 0.0


def test_a_complex_element_of_a_block_is_nan_and_the_others_are_kept():
    from pydyn import matlab as ml
    a = np.array([[-1.0, 4.0]])
    with pytest.raises(ml.Unsupported):
        ml.power(a, 0.5)
    with ml.complex_as_nan():
        r = ml.power(a, 0.5)
    assert np.isnan(r[0, 0]) and r[0, 1] == 2.0
    with pytest.raises(ml.Unsupported):
        ml.power(a, 0.5)
