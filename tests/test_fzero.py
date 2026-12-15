# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""``fzero`` of MATLAB code is Octave 8.4's ``fzero.m`` (pydyn.fzero), not Brent's method.

Every row below is Octave 8.4 (octave-cli, the same calls): the solution, ``fval``, ``info``, ``iterations``, ``funcCount`` and
the final bracket, as the 16 hex digits of ``num2hex`` (bit for bit)."""
import struct

import numpy as np
import pytest

from pydyn import matlab as M

DEFS = """
function stop = ofn(x, optv, st)
  stop = optv.iteration >= 2;
end
f1 = @(x) x^3 - 2;
f2 = @(x) cos(x) - x;
f3 = @(x) exp(x) - 3;
f4 = @(x) x*(x-1)*(x+2) - 0.3;
f5 = @(x) sign(x)*abs(x)^(1/3);
f6 = @(x) atan(x - 0.2) * 1e-3;
f7 = @(x) x - 1e-8;
f8 = @(x) tanh(50*(x-0.7)) + 0.1*(x-0.7);
f9 = @(x) x^2 - 4;
f10 = @(x) log(x) + x - 3;
"""

#: name -> (call, [x, fval, info, iterations, funcCount, bracketx(1), bracketx(2), brackety(1), brackety(2)]) from Octave 8.4
CASES = {
    'f1_s': (
        'fzero(f1, 1.5)',
        ['3ff428a2f98d728b', '0000000000000000', '1', '6', '12', '3ff428a2f98d728b', '3ff428a2f98d728b', '0000000000000000', '0000000000000000']),
    'f1_b': (
        'fzero(f1, [0 3])',
        ['3ff428a2f98d728b', '0000000000000000', '1', '10', '12', '3ff428a2f98d728b', '3ff428a2f98d728b', '0000000000000000', '0000000000000000']),
    'f2_s0': (
        'fzero(f2, 0)',
        ['3fe7a695dd83ce28', '3cd4000000000000', '1', '6', '17', '3fe7a695dd83ce28', '3fe7a695dd83ce2f', '3cd4000000000000', 'bcb0000000000000']),
    'f2_s1': (
        'fzero(f2, 1)',
        ['3fe7a695dd83ce2e', '0000000000000000', '1', '5', '13', '3fe7a695dd83ce2e', '3fe7a695dd83ce2e', '0000000000000000', '0000000000000000']),
    'f3_s': (
        'fzero(f3, 0)',
        ['3ff193ea7aad030e', '3ce4000000000000', '1', '6', '17', '3ff193ea7aad030a', '3ff193ea7aad030e', 'bcc0000000000000', '3ce4000000000000']),
    'f3_b': (
        'fzero(f3, [-5 5])',
        ['3ff193ea7aad030e', '3ce4000000000000', '1', '14', '16', '3ff193ea7aad030a', '3ff193ea7aad030e', 'bcc0000000000000', '3ce4000000000000']),
    'f4_s': (
        'fzero(f4, 0.5)',
        ['3ff16d36bd609ec0', 'bceb000000000000', '1', '10', '19', '3ff16d36bd609ec0', '3ff16d36bd609ec4', 'bceb000000000000', '3cb8000000000000']),
    'f4_b': (
        'fzero(f4, [0.5 3])',
        ['3ff16d36bd609ec7', '3ce9800000000000', '1', '10', '12', '3ff16d36bd609ec3', '3ff16d36bd609ec7', 'bcc2000000000000', '3ce9800000000000']),
    'f5_b': (
        'fzero(f5, [-1 2])',
        ['bcacccccccccccce', 'bed8859b5bd7e471', '1', '5', '7', 'bcacccccccccccce', '3ca0000000000000', 'bed8859b5bd7e471', '3ed428a2f98d728f']),
    'f6_s': (
        'fzero(f6, 3)',
        ['3fc999999999999a', '0000000000000000', '1', '6', '14', '3fc999999999999a', '3fc999999999999a', '0000000000000000', '0000000000000000']),
    'f7_s0': (
        'fzero(f7, 0)',
        ['3e45798ed6fd5904', 'bcb666666c000000', '1', '3', '5', '3e45798ed6fd5904', '3e45798ee2308c3b', 'bcb666666c000000', '3b00000000000000']),
    'f8_s': (
        'fzero(f8, 0.1)',
        ['3fe6666666666666', '0000000000000000', '1', '11', '22', '3fe6666666666666', '3fe6666666666666', '0000000000000000', '0000000000000000']),
    'f8_b': (
        'fzero(f8, [0 5])',
        ['3fe6666666666666', '0000000000000000', '1', '12', '14', '3fe6666666666666', '3fe6666666666666', '0000000000000000', '0000000000000000']),
    'f9_s': (
        'fzero(f9, -3)',
        ['c000000000000003', '3cf8000000000000', '1', '8', '16', 'c000000000000003', 'bfffffffffffffff', '3cf8000000000000', 'bcd0000000000000']),
    'f9_s100': (
        'fzero(f9, 100)',
        ['4000000000000000', '0000000000000000', '1', '6', '14', '4000000000000000', '4000000000000000', '0000000000000000', '0000000000000000']),
    'f9_zero': (
        'fzero(f9, 2)',
        ['4000000000000000', '0000000000000000', '1', '0', '2', '4000000000000000', '4000000000000000', '0000000000000000', '0000000000000000']),
    'f9_endzero': (
        'fzero(f9, [2 5])',
        ['4000000000000000', '0000000000000000', '1', '0', '2', '4000000000000000', '4000000000000000', '0000000000000000', '0000000000000000']),
    'f10_s': (
        'fzero(f10, 1)',
        ['4001a9dc7698f4a2', '0000000000000000', '1', '6', '15', '4001a9dc7698f4a2', '4001a9dc7698f4a2', '0000000000000000', '0000000000000000']),
    'f10_b': (
        'fzero(f10, [0.5 10])',
        ['4001a9dc7698f4a2', '0000000000000000', '1', '6', '8', '4001a9dc7698f4a2', '4001a9dc7698f4a2', '0000000000000000', '0000000000000000']),
    'tolx3': (
        "fzero(f1, 1.5, optimset('TolX', 1e-3))",
        ['3ff423641d5c0077', 'bf78f479899fa700', '1', '4', '10', '3ff423641d5c0077', '3ff429201eff6ea9', 'bf78f479899fa700', '3f42a03a34c43000']),
    'tolx6lower': (
        "fzero(f1, 1.5, optimset('tolx', 1e-6))",
        ['3ff428a45859283f', '3eda1a3fd0980000', '1', '5', '11', '3ff428a2e089e3c5', '3ff428a45859283f', 'be9dc7c297000000', '3eda1a3fd0980000']),
    'maxiter3': (
        "fzero(f1, [0 3], optimset('MaxIter', 3))",
        ['3ff6bf8e4c93225e', '3febf7b4df0e4f28', '0', '3', '5', '3fcc71c71c71c71c', '3ff6bf8e4c93225e', 'bfffd30cfe3e81ee', '3febf7b4df0e4f28']),
    'maxiter0': (
        "fzero(f1, [0 3], optimset('MaxIter', 0))",
        ['7ff8000000000000', '7ff8000000000000', '0', '0', '2', '0000000000000000', '4008000000000000', 'c000000000000000', '4039000000000000']),
    'maxfev5': (
        "fzero(f1, [0 3], optimset('MaxFunEvals', 5))",
        ['3ff6bf8e4c93225e', '3febf7b4df0e4f28', '0', '3', '5', '3fcc71c71c71c71c', '3ff6bf8e4c93225e', 'bfffd30cfe3e81ee', '3febf7b4df0e4f28']),
    'maxfev4s': (
        "fzero(f1, 1.5, optimset('MaxFunEvals', 4))",
        ['7ff8000000000000', '7ff8000000000000', '0', '0', '6', '3ff2000000000000', '3ff8000000000000', 'bfe2700000000000', '3ff6000000000000']),
    'outfcn2': (
        "fzero(f4, [0.5 3], optimset('OutputFcn', @ofn))",
        ['3ffc9aa518085bf4', '4014232b78c89cbb', '-1', '2', '4', '3fe26a9460216fce', '3ffc9aa518085bf4', 'bfedbbf1f92da088', '4014232b78c89cbb']),
    'fvc': (
        "fzero(f4, [0.5 3], optimset('FunValCheck', 'on', 'TolX', 1e-9, 'Display', 'iter'))",
        ['3ff16d36bdc0d3d6', '3e3678abfc000000', '1', '10', '12', '3ff16d36bd609ec3', '3ff16d36bdc0d3d6', 'bcc2000000000000', '3e3678abfc000000']),
    'fvc_upper': (
        "fzero(f4, [0.5 3], optimset('FunValCheck', 'ON'))",
        ['3ff16d36bd609ec7', '3ce9800000000000', '1', '10', '12', '3ff16d36bd609ec3', '3ff16d36bd609ec7', 'bcc2000000000000', '3ce9800000000000']),
    'x0three': (
        'fzero(f4, [0.5 3 99])',
        ['3ff16d36bd609ec7', '3ce9800000000000', '1', '10', '12', '3ff16d36bd609ec3', '3ff16d36bd609ec7', 'bcc2000000000000', '3ce9800000000000']),
    'x0col': (
        'fzero(f4, [0.5; 3])',
        ['3ff16d36bd609ec7', '3ce9800000000000', '1', '10', '12', '3ff16d36bd609ec3', '3ff16d36bd609ec7', 'bcc2000000000000', '3ce9800000000000']),
    'x0rev': (
        'fzero(f4, [3 0.5])',
        ['3ff16d36bd609ec7', '3ce9800000000000', '1', '10', '12', '3ff16d36bd609ec3', '3ff16d36bd609ec7', 'bcc2000000000000', '3ce9800000000000']),
}


def _hex(x):
    return struct.pack(">d", float(x)).hex()


def _run(code):
    with np.errstate(invalid="raise", divide="ignore", over="ignore"):
        return M.run(code, {})


def test_fzero_in_matlab_code_is_octaves_bit_for_bit():
    """31 calls (scalar starts with the bracketing search, intervals, TolX, MaxIter, MaxFunEvals, OutputFcn, FunValCheck,
    a singular point with info -5, a start or end point that is a zero, an x0 with three elements, a column, reversed)."""
    lines = [f"[x, fv, i, o] = {call}; R_{n} = {{x, fv, i, o}};" for n, (call, _) in CASES.items()]
    v = _run(DEFS + "\n".join(lines))
    for n, (_, ref) in CASES.items():
        x, fv, i, o = v["R_" + n].items
        got = [_hex(x), _hex(fv), str(int(i)), str(int(o["iterations"])), str(int(o["funcCount"])),
               _hex(o["bracketx"][0, 0]), _hex(o["bracketx"][0, 1]), _hex(o["brackety"][0, 0]), _hex(o["brackety"][0, 1])]
        assert got == ref, n


def test_exit_flags_and_the_output_struct():
    v = _run(DEFS + "f4 = @(x) x*(x-1)*(x+2) - 0.3;\n[x, fv, i, o] = fzero(f4, [0.5 3], optimset('OutputFcn', @ofn));\n"
             "[x2, fv2, i2, o2] = fzero(f4, [0.5 3], optimset('MaxIter', 3));\n[x3, fv3, i3, o3] = fzero(@(x) sign(x)*abs(x)^(1/3), [-1 2]);\n"
             "[x4, fv4, i4, o4] = fzero(f4, [0.5 3], optimset('MaxFunEvals', 2));")
    assert (float(v["i"]), float(v["i2"]), float(v["i4"])) == (-1, 0, 0)         # user stop, iterations, evaluations
    assert float(v["i3"]) == 1 and float(v["o3"]["iterations"]) == 5
    assert v["o"]["algorithm"] == "bisection, interpolation"
    assert np.isnan(float(v["x4"])) and np.isnan(float(v["fv4"]))                  # the loop never ran: x and fval stay NaN
    assert v["o"]["bracketx"].shape == (1, 2) and v["o"]["brackety"].shape == (1, 2)


def test_a_singular_point_gives_minus_five():
    """A step function crossing zero: the slope of the final bracket against the first is huge, so info = -5 (Octave's test)."""
    v = _run("[x, fv, i, o] = fzero(@(x) sign(x - 0.3) + (x - 0.3), [0 1]);")
    assert float(v["i"]) == -5


@pytest.mark.parametrize("code,ident,msg", [
    ("fzero(@(x) x^2 + 1, 1)", "Octave:fzero:bracket", "not a valid initial bracketing"),
    ("fzero(@(x) x^2 + 1, [0 1])", "Octave:fzero:bracket", "not a valid initial bracketing"),
    ("fzero(@(x) NaN, [0 1], optimset('FunValCheck', 'on'))", "Octave:fzero:isnan", "NaN value encountered"),
    ("fzero(@(x) NaN, [0 1])", "Octave:fzero:bracket", "not a valid initial bracketing"),
    ("fzero(@(x) x, [])", "Octave:index-out-of-bounds", r"x0\(1\): out of bound 0 \(dimensions are 0x0\)"),
    ("fzero(@(x) x - 1, [0 3], [])", "Octave:invalid-fun-call", "Invalid call to optimget"),
])
def test_fzero_errors_are_octaves(code, ident, msg):
    with pytest.raises(M.MatlabError, match=msg) as ei:
        _run("y = " + code + ";")
    assert ei.value.identifier == ident


def test_option_names_are_optimsets_not_case_insensitive_field_names():
    """``optimset ('tolx', ...)`` stores ``TolX`` (a prefix, any case); a field written by hand as ``o.tolx`` is not an option:
    Octave's optimget looks up the exact name, so it runs with the default TolX (12 evaluations, not 10)."""
    v = _run("f1 = @(x) x^3 - 2;\no = optimset('tolx', 1e-3); n = fieldnames(o);\np.tolx = 1e-3;\n"
             "[x1, fv, i1, o1] = fzero(f1, 1.5, o);\n[x2, fv, i2, o2] = fzero(f1, 1.5, p);\n"
             "d = optimset('fzero'); q = optimset(d, 'TolX', 1e-3); [x3, fv, i3, o3] = fzero(f1, 1.5, q);\n"
             "m = optimset(optimset('MaxIter', 4), optimset('TolX', 1e-3, 'MaxIter', []));")
    assert list(v["o"]) == ["TolX"] and list(v["d"]) == ["Display", "FunValCheck", "MaxFunEvals", "MaxIter", "OutputFcn", "TolX"]
    assert float(v["o2"]["funcCount"]) == 12 and float(v["o1"]["funcCount"]) == float(v["o3"]["funcCount"]) == 10
    assert list(v["m"]) == ["MaxIter", "TolX"] and float(v["m"]["MaxIter"]) == 4


@pytest.mark.parametrize("code,msg", [
    ("fzero(@(x) [x - 1; x - 2], [0 3])", "not a scalar"),
    ("fzero(@(x) sqrt(x), [-1 2])", "complex or undefined"),
    ("fzero(@(x) x - 1, [0 3], optimset('OutputFcn', 5))", "OutputFcn"),
    ("fzero(@(x) x - 1, [0 3], optimset('MaxIter', [1 2]))", "MaxIter"),
])
def test_fzero_refuses_what_it_cannot_do_as_octave_does(code, msg):
    with pytest.raises(M.Unsupported, match=msg):
        _run("y = " + code + ";")


def test_fzero_with_funvalcheck_takes_the_first_element():
    """guarded_eval of fzero.m: ``fx = fx(1)``."""
    v = _run("[x, fv, i] = fzero(@(x) [x - 1; 7], [0 3], optimset('FunValCheck', 'on'));")
    assert float(v["x"]) == 1.0 and float(v["i"]) == 1


def test_compiled_path_calls_the_same_fzero(tmp_path, monkeypatch):
    """``rt.multi('fzero', ...)`` of a compiled steady-state helper."""
    from pydyn import fzero as Z
    from test_matlab import SSMODEL, build
    import pydyn
    files = {"root3.m": "function [a, info] = root3(x)\n[a, fv, info, o] = fzero(@(z) z^3 - 2, 1.5, optimset('TolX', 1e-12));\n"}
    m = build(tmp_path, SSMODEL + "steady_state_model;\n[cc, info] = root3(cbar);\nkbar = cc;\nc = cbar;\nk = kbar;\nend;\n", files=files)
    calls = []
    real = Z.fzero
    monkeypatch.setattr(Z, "fzero", lambda *a, **k: (calls.append(k["tolx"]), real(*a, **k))[1])
    ys, params = pydyn.steady_state(m)
    assert calls and set(calls) == {1e-12}
    assert m.matlab_functions["root3"].mode == "compiled"
    assert params[m._ip["kbar"]] == pytest.approx(2 ** (1 / 3), abs=1e-11)


def test_priors_fzero_is_the_same_port():
    from pydyn.priors import octave_fzero
    x, fval, info = octave_fzero(lambda t: t ** 3 - 2, 1.5)
    assert _hex(x) == CASES["f1_s"][1][0] and info == 1
