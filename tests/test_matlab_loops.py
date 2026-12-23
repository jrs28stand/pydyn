# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Loops and functions translated by pydyn.matlab_loops give what the interpreter gives: every variable (type, shape, memory layout,
bytes, the sign of a NaN), the error, the number of steps counted and the state of the random streams, for hand-written pieces and for
random programs."""
import os
import random

import numpy as np
import pytest

import pydyn.matlab as ml
import pydyn.matlab_loops as mlo
from pydyn import reflapack


def _bits(v):
    if isinstance(v, np.ndarray):
        return ("array", v.dtype.str, v.shape, v.strides if v.size > 1 else None, v.tobytes("F"))
    if isinstance(v, (np.float64, np.bool_)):
        return (type(v).__name__, v.tobytes())
    if isinstance(v, ml.Cell):
        return ("cell", v.shape, tuple(_bits(x) for x in v.items))
    if isinstance(v, dict):
        return ("struct", tuple((k, _bits(x)) for k, x in v.items()))
    return (type(v).__name__, v if isinstance(v, str) else None)


def _run(text, variables, enabled, base=False):
    body, funcs = ml.parse(text)
    I = ml.Interpreter(None)
    sc = I.base if base else ml.Scope(funcs=funcs)
    sc.funcs = funcs
    sc.vars.update({k: (v.copy(order="K") if isinstance(v, np.ndarray) else v) for k, v in variables.items()})
    before = {k: _bits(v) for k, v in sc.vars.items()}
    held = dict(sc.vars)
    I.scope_stack.append(sc)
    old = mlo.ENABLED
    mlo.ENABLED = enabled
    err = None
    try:
        with np.errstate(all="ignore"):
            I.exec_block(body, sc)
    except (ml.MatlabError, ml.Unsupported, ml._ReturnSig) as exc:
        err = (type(exc).__name__, str(exc))
    except ml.PY_ERRORS as exc:
        err = ("raw", type(exc).__name__)
    finally:
        mlo.ENABLED = old
    assert before == {k: _bits(v) for k, v in held.items()}, "a value of the caller was changed in place"
    rng = I.get_rng()
    draws = (rng.u.uniforms(3).tobytes(), rng.n.normals(3).tobytes())
    return {k: _bits(v) for k, v in sc.vars.items()}, err, I.steps, draws


@pytest.fixture
def eager(monkeypatch):
    monkeypatch.setattr(mlo, "THRESHOLD", 0)
    monkeypatch.setattr(mlo, "PASSES", 0)
    mlo.STATS.update(run=0, bail=0, built=0, refused=0)


def _same(text, variables=None, runs=True):
    n = mlo.STATS["run"]
    want = _run(text, variables or {}, False)
    got = _run(text, variables or {}, True)
    assert got[1] == want[1], text
    for k in want[0]:
        assert got[0].get(k) == want[0][k], (k, text)
    assert got == want, text
    if runs is not None:
        assert (mlo.STATS["run"] > n) is runs, (mlo.STATS, text)


A = np.arange(12.0).reshape(3, 4) / 7 + 0.3
V = {"A": A, "AF": np.asfortranarray(A), "v": np.array([[1.5, -2.0, 0.25, 4.0]]), "w": np.array([[0.5], [1.0], [2.0]]),
     "n": np.float64(20), "x": np.float64(0.7), "flag": np.bool_(True), "e0": np.zeros((0, 0)), "nn": np.array([[1.0, np.nan, 3.0, -np.nan]]),
     "L": np.array([[True, False, True, True]]), "s": "text"}

PIECES = """
y = zeros(1,n); for i=2:n, y(i) = 0.5*y(i-1) + x^i - i/3; end
y = zeros(n,1); for i=2:n, y(i,1) = 0.5*y(i-1) + exp(-x*i); end
y = zeros(n,n); for i=1:n, for j=i:n, y(i,j) = i*10+j; y(j,i) = -y(i,j); end, end
y = zeros(n,n); for i=1:n, for j=i+1:n, y(j) = i*10+j; end, end
y = []; for i=1:n, y(i) = i^2; end
y = []; for i=1:n, y(end+1) = i^2; end
y = []; for i=1:n, y = [y i*x]; end
y = []; for i=1:n, y = [y; i x i-1]; end
y = []; for i=1:n, y(:,i) = w*i; end
y = []; for i=1:n, y(i,:) = v*i; end
y = zeros(3,n); y(:,1) = w; for t=2:n, y(:,t) = 0.9*y(:,t-1) + randn(3,1); end
y = zeros(3,n); B = A(:,1:3)/9; for t=2:n, y(:,t) = B*y(:,t-1) + w*randn; end
y = zeros(n,4); for t=2:n, y(t,:) = y(t-1,:)*0.4 + v; end
s0 = 0; for i=1:n, if mod(i,2)==0, continue, end, s0 = s0 + i; if s0 > 7, break, end, end
s0 = 0; i = 0; while i < n && s0 < 100, i = i + 1; s0 = s0 + i*rand; end
s0 = 0; i = 0; while true, i = i + 1; if i > 9 || s0 > 5, break; end, s0 = s0 + rand + randn; end
f = false; k = 0; while ~f, k = k+1; f = k >= n; end
f = 0; k = 0; while ~f, k = k+1; if k >= n, f = true; end, end
for i=1:n, for j=i+1:n, q = i+j; end, end
for i=n:-1:1, u(i) = i; end
for i=1:n, u(n+1-i) = L(1); end
for i=1:n, u(i) = i > 3; end
L2 = L; for i=1:4, L2(i) = i*0; end
L2 = L; for i=1:4, L2(1,i) = ~L2(1,i); end
for i=1:n, z = A(2,:)*A(3,:)'; q = sum(A(:,2)); end
for i=1:n, z = A*A'; r = z(2,3); z(1,2) = i; q = z*z; end
m = zeros(3,4); for i=1:3, for j=1:4, m(i,j) = AF(i,j)*2; end, end, q = sum(m), p = m*m';
for i=1:6, switch i, case 1, q = 5; case {2,3}, q = i; otherwise, q = -i; end, end
for i=0:0.1:1, q = i; end
for i=0:0.1:1, q = floor(i*10) + round(-i) + ceil(i) + fix(-i) + sign(i-0.5) + abs(i); end
for i=1:n, q = max(i,3); r = min(x,i); t = max(v); [a, b] = min(v); c = isnan(q); end
for i=1:4, q(i) = nn(i) + 1; r(i) = -nn(i); if isnan(nn(i)), c = i; end, end
for i=1:n, a = i; b = a; a = b*2; c = a/b; end
for i=1:4, d = sqrt(v(i)^2); g(i) = d; end
for i=1:n, h = 3:i; k(i) = length(h) + numel(h) + size(h,1) + size(h,2) + isempty(h); end
for i=1:n, disp(['step ' num2str(i)]); fprintf('%d\\n', i); q = i; end
for i=1:n, y = x'; y2 = (i+1)'; z = -v'; end
for i=1:n, y = [1 2; i 4]; y(2,1) = 7; z = y; y(1,1) = 0; end
y = 1; for i=1:n, y(i) = i; end
y = 1; for i=1:n, y(1) = y + i; end
for i=1:4, L3 = v > 0; c(i) = L3(i) & L(i); d(i) = L3(i) | ~L(i); end
for i=v, q = i; end
for i=1:n, q = pi*eps + Inf*0; r = true; end
for i=1:n, q = A(end,end) + A(end) + v(end-1) + A(i,1)*(i<3); if i==3, break, end, end
y=A; for i=1:3, y(i,:) = 0; y(:,i) = i; end
y=A; for i=1:3, y(i,2:3) = [i 5]; y([1 2], i) = 1; end
for i=1:n, x2 = i; for x2 = 1:2, x3 = x2; end, end
for i=1:n, k1 = A(:); k2 = A(:,:); k3 = A(2:3,[1 2]); end
""".strip().split("\n")


@pytest.mark.parametrize("octave", [False, True])
def test_pieces(eager, octave):
    with reflapack.octave_exact(octave):
        for p in PIECES:
            _same(p, V)


#: not run by a translation, or given up at run time
OTHERS = """
y = zeros(1,3); for i=1:5, y(i) = v(i); end
for i=1:4, y(i) = v(i/2); end
for i=1:4, y(i) = v(0); end
for i=1:5, y(i) = log(v(i)); end
for i=1:4, y(i) = v(i)^0.5; end
for i=1:4, y = undefined_thing(i); end
for i=1:4, if i == 3, error('no'); end, y = i; end
for i=1:4, q = 1/(i-3); end
for i=1:4, randn; q = randn; if i > 3, r = v(9); end, end
for i=1:4, q = A*A; end
for i=1:4, c{i} = i; end
for i=1:4, z.a = i; end
for i=1:4, q = i; if q > 2, clear q, end, end
for i=1:4, s = [s 'a']; end
for i=1:5, if nn(i), q = i; end, end
y = A; for i=1:9, y(9*i) = 3; end
for i=1:4, y = e0(i); end
for i=1:4, if i==4, q = r; end, w1 = i; end
for i=1:4, A(:,2) = []; end
""".strip().split("\n")


def test_what_the_interpreter_has_to_run(eager):
    for p in OTHERS:
        _same(p, V, runs=None)


FUNCS = """
function [r, k] = f(a, b)
if nargin < 2
  b = 2;
end
r = a; k = 0;
while r > 1
  r = r/b; k = k + 1;
  if k > 20, return, end
end
end
function y = g(M, p)
y = zeros(size(M,1), 1);
for i=1:size(M,1)
  y(i) = f(M(i,1), 2 + p) + M(i,2);
end
y(2) = p;
end
function h(x)
q = 1;
end
function r = fact(n)
if n < 2, r = 1; else r = n*fact(n-1); end
end
function r = st(P, i)
r = P.b(i) + P.c.d;
end
"""


def test_functions(eager):
    P = ml.Struct(b=np.array([[1.0, 2.0, 3.0]]), c=ml.Struct(d=np.float64(4)))
    for text in ("for i=1:30, [a(i), b] = f(i*3.3); c = f(100+i, 3); end",
                 "for i=1:10, y = g(A, i); end",
                 "for i=1:10, y = fact(i); end",
                 "k = @(z) z^2 + x; for i=1:10, y(i) = k(i); end",
                 "k = @(z, u) z*u; for i=1:10, y = k(A, i); end",
                 "k = @fact; for i=1:10, y(i) = k(i); end",
                 "for i=1:3, y(i) = st(P, i) + P.b(i) + P.c.d; end",
                 "for i=1:10, h(i); end",
                 "for i=1:5, y = f(i, 2, 3); end",
                 "for i=1:5, y = h(3); end",
                 "for i=1:70, y = fact(i); end"):
        _same(_script(text), {**V, "P": P}, runs=None)


def _script(text):
    """A script and the functions of FUNCS."""
    return text + "\n" + FUNCS


def test_recursion_limit_and_steps(eager, monkeypatch):
    monkeypatch.setattr(ml, "MAX_STEPS", 3000)
    monkeypatch.setitem(mlo._NS, "_MAX", 3000)
    for text in ("i = 0; while true, i = i + 1; end", "for j=1:100, i = 0; while i < 100, i = i + 1; end, end"):
        want, got = _run(text, {}, False), _run(text, {}, True)
        assert want[1] == got[1] and "step limit" in want[1][1]


def test_names_that_look_like_companions(eager):
    _same("x = zeros(1,9); x_m = 3; x_n = 4; x_r = 5; x_b = 6; x_o = 7; for i=1:9, x(i) = x_m+x_n+x_r+x_b+x_o; m_x = i; v_x = x(i); end")


def test_long_random_streams(eager):
    _same("y = 0; for i=1:3000, if rand < 0.3, y = y + randn; end, if i == 700, r = randn(2,3); end, end")


# ---------------------------------------------------------------------- random programs
class _Prog:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.scal = ["a", "b", "c", "x", "n"]
        self.arr = ["A", "v", "w", "y", "z", "nn", "AF"]
        self.loop = []
        self.depth = 0

    def ix(self):
        r = self.r
        o = ["1", "2", "end", "3"] + self.loop * 4 + [f"{q}+1" for q in self.loop] + [f"{q}-1" for q in self.loop]
        return r.choice(o) if r.random() < 0.95 else r.choice(["a", "n/2", "0", "L", "b*2", "true"])

    def s(self, d=0):
        r = self.r
        p = r.random()
        if d > 3 or p < 0.25:
            return r.choice(self.scal + self.loop + ["0.5", "2", "1", "-1", "0", "1e3", "x", "flag", "randn", "rand"])
        if p < 0.45:
            a = r.choice(self.arr)
            return f"{a}({self.ix()})" if r.random() < 0.6 else f"{a}({self.ix()},{self.ix()})"
        if p < 0.75:
            return f"({self.s(d + 1)} {r.choice('+-**+-/')} {self.s(d + 1)})"
        if p < 0.9:
            f = r.choice(["exp", "abs", "floor", "sign", "sqrt", "round", "fix", "ceil", "cos", "log", "tanh", "isnan", "double"])
            return f"{f}({self.s(d + 1)})"
        if p < 0.94:
            return f"{r.choice(['max', 'min', 'mod', 'rem'])}({self.s(d + 1)}, {self.s(d + 1)})"
        if p < 0.97:
            return f"{r.choice(['sum', 'numel', 'length', 'norm', 'max', 'prod', 'mean'])}({self.m(d + 1)})"
        return f"{self.s(d + 1)}^{r.choice(['2', '3', '0.5', '-1', 'a'])}"

    def m(self, d=0):
        r = self.r
        p = r.random()
        if d > 2 or p < 0.3:
            return r.choice(self.arr)
        if p < 0.45:
            a = r.choice(self.arr)
            return r.choice([f"{a}(:,{self.ix()})", f"{a}({self.ix()},:)", f"{a}(:)", f"{a}(1:2)", f"{a}'"])
        if p < 0.65:
            return f"({self.m(d + 1)} {r.choice(['+', '-', '.*', './'])} {self.s(d + 1)})"
        if p < 0.75:
            return f"({self.m(d + 1)}{r.choice(['+', '-', '.*', '*'])}{self.m(d + 1)})"
        if p < 0.85:
            return f"[{self.s(d + 1)} {self.s(d + 1)}]" if r.random() < 0.5 else f"[{self.m(d + 1)}; {self.m(d + 1)}]"
        return r.choice(["zeros(3,4)", "ones(1,4)", "randn(3,1)", "eye(3)", f"abs({self.m(d + 1)})", f"cumsum({self.m(d + 1)})",
                         f"sum({self.m(d + 1)})", "zeros(1,n)", "[]", "1:4"])

    def cond(self):
        r = self.r
        p = r.random()
        if p < 0.6:
            return f"{self.s(2)} {r.choice(['<', '>', '<=', '>=', '==', '~='])} {self.s(2)}"
        if p < 0.75:
            return f"({self.cond()}) {r.choice(['&&', '||', '&', '|'])} ({self.cond()})"
        if p < 0.85:
            return f"~({self.cond()})"
        return r.choice(["flag", "L(1)", self.s(2), f"isempty({self.m(1)})", f"any({self.m(1)} > 1)", "L"])

    def stmt(self):
        r = self.r
        p = r.random()
        self.depth += 1
        try:
            if p < 0.3:
                t = r.choice(self.scal[:3] + ["d", "g"])
                return f"{t} = {self.s() if r.random() < 0.93 else self.m()};"
            if p < 0.6:
                a = r.choice(["y", "z", "u", "y", "z", "AF", "K"])
                ix = r.choice([self.ix(), f"{self.ix()},{self.ix()}"])
                return f"{a}({ix}) = {self.s() if r.random() < 0.9 else self.cond()};"
            if p < 0.68:
                a = r.choice(["y", "z", "u"])
                return f"{a}({r.choice([':,' + self.ix(), self.ix() + ',:', ':', '1:2'])}) = {r.choice([self.s(2), self.m(1)])};"
            if p < 0.75:
                return f"{r.choice(['y', 'z', 'u', 'K2'])} = {self.m()};"
            if p < 0.88 and self.depth < 4:
                e = f" else {self.stmt()}" if r.random() < 0.4 else f" elseif {self.cond()}, {self.stmt()}" if r.random() < 0.2 else ""
                return f"if {self.cond()}, {self.stmt()}{e} end;"
            if p < 0.9 and self.loop:
                return f"if {self.cond()}, {r.choice(['break', 'continue'])}; end;"
            if self.depth < 4:
                return self.for_()
            return "c = c + 1;"
        finally:
            self.depth -= 1

    def for_(self, lo=1):
        r = self.r
        q = ["i", "j", "k"][len(self.loop) % 3]
        if q in self.loop:
            return "a = a + 1;"
        if r.random() < 0.12:
            return f"it = 0; while it < 9 && {self.cond()}, it = it + 1; {self.stmt()} {self.stmt()} end;"
        e = r.choice(["1:3", "1:4", "2:n", "n:-1:1", "1:2:n", "2:3", "1:length(v)", "0:3", "0:0.5:2", "v", "1:size(A,1)", "3:1"] +
                     [f"{p}+1:3" for p in self.loop] + [f"1:{p}" for p in self.loop])
        self.loop.append(q)
        body = " ".join(self.stmt() for _ in range(r.randint(1, 4)))
        self.loop.pop()
        return f"for {q}={e}, {body} end;"


def _program(seed):
    p = _Prog(seed)
    return f"{p.for_() if p.r.random() < 0.8 else 'for i=1:6, ' + p.stmt() + ' end;'} {p.for_()}"


FUZZ = {**V, "a": np.float64(1.25), "b": np.float64(2), "c": np.float64(0), "y": np.zeros((3, 4)), "z": np.zeros((1, 6)),
        "K": np.array([[True, False], [False, False]])}


def test_random_programs(eager):
    n, start = int(os.environ.get("PYDYN_LOOP_FUZZ", "400")), int(os.environ.get("PYDYN_LOOP_FUZZ_START", "0"))
    ran = 0
    for seed in range(start, start + n):
        text = _program(seed)
        b = mlo.STATS["run"]
        with reflapack.octave_exact(seed % 2 == 1):
            want = _run(text, FUZZ, False)
            got = _run(text, FUZZ, True)
        for k in want[0]:
            assert got[0].get(k) == want[0][k], (seed, k, text)
        assert got == want, (seed, text, want[1:3], got[1:3])
        ran += mlo.STATS["run"] > b
    assert ran > 0.2 * n, (ran, n, mlo.STATS)
