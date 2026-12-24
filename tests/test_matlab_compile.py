# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Straight-line MATLAB functions compiled to Python (pydyn.matlab_compile) give, bit for bit, what the interpreter gives: the
functions ``+<fname>/+block/dynamic_<k>.m`` / ``static_<k>.m`` that the preprocessor writes for the block decomposition of the models of
Dynare's tests folder, in the default arithmetic and in Octave mode, with the errors the interpreter raises where it raises."""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import pydyn.blocks as B
import pydyn.matlab as ml
import pydyn.matlab_compile as mc
from pydyn import reflapack
from pydyn.preprocessor import find_preprocessor

TESTS = Path(os.environ.get("PYDYN_DYNARE_TESTS", "/home/claude/dl/src72/tests"))
MODELS = ["block_bytecode/lola_solve_one_boundary", "block_bytecode/lola_solve_one_boundary_mfs1",
          "block_bytecode/lola_solve_one_boundary_mfs2", "block_bytecode/lola_solve_one_boundary_mfs3", "block_bytecode/ireland",
          "solve_algo_12_14/purely_backward_12", "solve_algo_12_14/purely_forward_12", "solve_algo_12_14/purely_static_12",
          "solve_algo_12_14/simul_backward_12", "kalman/block/fs2000", "deterministic_simulations/rbc_det5", "ep/rbcii",
          "decision_rules/first_order/walsh"]

try:
    EXE = find_preprocessor(None)
except Exception:  # noqa: BLE001
    EXE = None
needs = pytest.mark.skipif(EXE is None or not (TESTS / "block_bytecode").exists(), reason="preprocessor or Dynare's tests not found")


def _same(a, b):
    """Equal bits, any NaN counting as equal to any NaN (its sign bit is the machine code's choice)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (np.ndarray, np.float64)):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype.kind != "f":
            return np.array_equal(a, b)
        nan = np.isnan(a)
        return np.array_equal(nan, np.isnan(b)) and np.where(nan, 0.0, a).tobytes() == np.where(nan, 0.0, b).tobytes()
    return a == b


def _block_functions(rel):
    mod = TESTS / (rel + ".mod")
    fname = mod.stem
    tmp = Path(tempfile.mkdtemp(prefix="pydyn_cmp_"))
    try:
        src = tmp / mod.name
        src.write_text(B._strip_use_dll(mod.read_text()))
        for ext in ("*.inc", "*.mat", "*.m"):
            for f in mod.parent.glob(ext):
                shutil.copy(f, tmp)
        res = subprocess.run([EXE, src.name, "onlymodel", f"-I{mod.parent}"], cwd=tmp, capture_output=True, text=True)
        driver = tmp / f"+{fname}" / "driver.m"
        if res.returncode != 0 or not driver.exists():
            pytest.skip(f"the preprocessor does not decompose {rel} into blocks")
        text = driver.read_text()
        structs = []
        for field, kind in (("block_structure", "dynamic"), ("block_structure_stat", "static")):
            st = B.parse_block_structure(text, field=field)
            if st["blocks"]:
                structs.append((st, kind))
        out = []
        for st, kind in structs:
            for k, b in st["blocks"].items():
                f = tmp / f"+{fname}" / "+block" / f"{kind}_{k}.m"
                if f.exists():
                    src_text = f.read_text()
                    _, fs = ml.parse(src_text)
                    out.append((st, kind, k, b, fs[f"{kind}_{k}"], fs, src_text))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _size(text, var):
    idx = [int(m) for m in re.findall(rf"\b{var}\((\d+)\)", text)]
    return max(idx, default=1)


def _args(st, kind, b, text, rng, dyn_tmp=None):
    col = lambda n: rng.uniform(0.6, 1.4, (n, 1))      # noqa: E731
    y = col(_size(text, "y"))
    x = rng.uniform(0.6, 1.4, (1, _size(text, "x")))
    p = col(_size(text, "params"))
    rv, cv, cp = (np.array(b.get(k, []), float).reshape(1, -1) for k in ("g1_sparse_rowval", "g1_sparse_colval", "g1_sparse_colptr"))
    if kind == "dynamic":
        T = np.full((st["dyn_tmp_nbr"], st["dyn_tmp_nbr"]), np.nan)
        return [y, x, p, col(_size(text, "steady_state")), rv, cv, cp, T]
    return [y, x, p, rv, cv, cp, np.full((st["tmp_nbr"], 1), np.nan)]


def _run(interp, f, funcs, args, nargout):
    try:
        with np.errstate(all="ignore"):
            return interp.call_user(f, funcs, [a.copy() if isinstance(a, np.ndarray) else a for a in args], nargout), None
    except Exception as exc:  # noqa: BLE001
        return None, (type(exc), str(exc))


@needs
@pytest.mark.parametrize("octave", [False, True])
def test_block_functions_compiled_equal_interpreted(octave):
    rng = np.random.default_rng(7)
    total = compiled = 0
    with reflapack.octave_exact(octave):
        for rel in MODELS:
            try:
                funcs_list = _block_functions(rel)
            except pytest.skip.Exception:
                continue
            for st, kind, k, b, f, fs, text in funcs_list:
                for nargout in (2, len(f.outs)) if kind == "dynamic" else (len(f.outs),):
                    for trial in range(3):
                        args = _args(st, kind, b, text, rng)
                        if trial == 1:                                   # negative / nan values: complex powers, errors
                            args[0] = args[0] - 1.0
                        if trial == 2:
                            args[0][::5] = np.nan
                        ref, cur = ml.Interpreter(None), ml.Interpreter(None)
                        cur.compile_straight = True
                        want, werr = _run(ref, f, fs, args, nargout)
                        got, gerr = _run(cur, f, fs, args, nargout)
                        assert werr == gerr, (rel, f.name, werr, gerr)
                        if werr is None:
                            assert len(want) == len(got)
                            assert all(_same(a, c) for a, c in zip(want, got)), (rel, f.name, nargout, trial)
                    total += 1
                    cur = ml.Interpreter(None)
                    cur.compile_straight = True
                    args = _args(st, kind, b, text, rng)
                    compiled += mc.build(cur, f, fs, mc.signature(args), nargout) is not None
    assert total > 100
    assert compiled / total > 0.95, (compiled, total)


def _fn(text, name="f"):
    _, fs = ml.parse(text)
    return fs[name], fs


def _both(text, args, nargout, name="f"):
    f, fs = _fn(text, name)
    ref, cur = ml.Interpreter(None), ml.Interpreter(None)
    cur.compile_straight = True
    want, werr = _run(ref, f, fs, args, nargout)
    got, gerr = _run(cur, f, fs, args, nargout)
    assert werr == gerr
    if werr is None:
        assert all(_same(a, b) for a, b in zip(want, got))
    return mc.try_call(cur, f, fs, [a.copy() if isinstance(a, np.ndarray) else a for a in args], nargout) is not None


SRC = """function [r, T] = f(y, p, T)
r = NaN(3, 1);
T(1) = y(1)^p(1) + exp(y(2)) / (1 - y(3));
r(1) = (T(1)) - (-y(2));
r(2) = log(y(1)) * sqrt(y(2)) + abs(y(3) - 2);
r(3) = getPowerDeriv(y(1), p(1), 1);
if nargout > 1
  T(2) = r(1);
end
end
"""


def test_subset_equal_and_errors():
    y = np.array([[1.3], [0.7], [0.4]])
    p = np.array([[0.4]])
    T = np.full((2, 2), np.nan)
    for args in ([y, p, T], [y * -1, p, T], [y * 0, p, T], [np.array([[-8.0], [1.0], [1.0]]), np.array([[1 / 3]]), T],
                 [np.array([[np.nan], [1.0], [1.0]]), p, T], [np.array([[1e300], [1e3], [1.0]]), p, T]):
        for nargout in (1, 2):
            assert _both(SRC, args, nargout) in (True, False)
    assert _both(SRC, [y, p, T], 2)          # the ordinary case is compiled


def test_outside_the_subset_stays_interpreted():
    y = np.array([[1.3], [0.7], [0.4]])
    for body in ("r = y(1); for i = 1:3, r = r + y(i); end", "r = y' * y;", "r = y(:);", "r = sum(y);", "r = y(1) < y(2);",
                 "r = y(i);", "r = y(4);", "r = y(1.5);", "r = zz(1);", "r = y(1) + 'a';", "k = y; k(1) = 2; r = k;"):
        text = f"function r = f(y)\ncontains_i = 1; i = 2;\n{body}\nend\n"
        assert _both(text, [y], 1) is False, body


def test_fresh_copies_and_aliasing():
    # the arguments are not changed by a function that writes into them; a second call sees the original values
    text = "function [y, r] = f(y)\ny(2) = y(1) * 2;\nr = y(2);\nend\n"
    y = np.array([[1.0], [5.0], [3.0]])
    f, fs = _fn(text)
    cur = ml.Interpreter(None)
    cur.compile_straight = True
    a = y.copy()
    o1 = cur.call_user(f, fs, [a], 2)
    assert np.array_equal(a, y) and o1[0][1, 0] == 2.0 and o1[1] == 2.0
    assert mc.try_call(cur, f, fs, [a], 2) is not None


def test_signature_change_and_one_by_one():
    text = "function r = f(x, p)\nr = x(1) + p(2);\nend\n"
    f, fs = _fn(text)
    cur = ml.Interpreter(None)
    cur.compile_straight = True
    assert cur.call_user(f, fs, [np.array([[1.0]]), np.array([[1.0], [2.0]])], 1)[0] == 3.0
    assert cur.call_user(f, fs, [np.array([[1.0, 5.0]]), np.array([[1.0], [2.0]])], 1)[0] == 3.0
    with pytest.raises(ml.MatlabError):                                        # out of range: the interpreter's own error
        cur.call_user(f, fs, [np.array([[1.0]]), np.array([[1.0]])], 1)


def test_results_with_nan_are_not_computed_twice(monkeypatch):
    """A Newton step out of the domain of a power gives NaN: the compiled function's result stands."""
    f, fs = _fn(SRC)
    I = ml.Interpreter(None)                                      # noqa: E741
    I.compile_straight = True
    y, p, T = np.array([[np.nan], [0.7], [0.4]]), np.array([[0.4]]), np.full((2, 2), np.nan)
    out = mc.try_call(I, f, fs, [y, p, T], 2)
    assert out is not None and np.isnan(out[0]).tolist() == [[True], [True], [True]]
    assert _both(SRC, [y, p, T], 2)
    neg = np.array([[-8.0], [1.0], [1.5]])                        # complex in MATLAB: the interpreter's error, or NaN as in Dynare's MEX file
    assert mc.try_call(I, f, fs, [neg, p, T], 2) is None
