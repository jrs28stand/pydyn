# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""Python side of ``_ckernels/occbin.c``: OccBin's piecewise-linear solver and its two filters, compiled.

``core(ob)`` gives the :class:`Core` of an :class:`pydyn.occbin.Occbin`, or None when the Python code has to run (no compiler, more than
three constraints, a condition with functions of the endogenous variables, a changed memo budget).  The Python code in ``occbin.py`` and
``occbin_filter.py`` is the definition.  In Octave mode and with ``PYDYN_REGROUP=0`` the results are its results bit for bit; otherwise
(``reflapack.regroup()``) the sums over the endogenous variables leave out the columns of the decision rule that are zero, and the
constraints beyond the last binding period come from one matrix product: last digits differ (tests/test_occbin_kernel.py)."""
from __future__ import annotations

import ast
import ctypes
import os

import numpy as np

from . import _ckernel as _ck
from . import reflapack as _rl
from .expr import NAMESPACE, Translator

_i, _d, _vp, _q = ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_int64
CALLBACK = ctypes.CFUNCTYPE(None, _i, ctypes.POINTER(_d))
KMAX = 3
NEED_REG, NEED_RULE, GIVE_UP = -1, -2, -3
_ready = [None]


@CALLBACK
def _numpy_scalar(what, x):
    """numpy's ``log`` of a scalar (not the C library's), and ``_engine``'s value of two likelihoods."""
    if what == 0:
        x[0] = float(np.log(np.float64(x[0])))
    else:
        lv = np.array([x[0], x[1]])
        mn = lv.min()
        x[0] = float(-2 * np.log(np.sum(np.exp(-(lv - mn) / 2))) + mn)


def _library():
    if _ready[0] is None:
        L = _ck.lib()
        if L is not None:
            B = _ck._numpy_blas()
            L.pydyn_occ_set.restype = None
            L.pydyn_occ_set.argtypes = [_vp] * 2
            L.pydyn_occ_set(ctypes.cast(B.scipy_dgesv_64_, _vp), ctypes.cast(B.scipy_dgetrf_64_, _vp))
            L.pydyn_occ_new.restype = _vp
            L.pydyn_occ_new.argtypes = [_i] * 5 + [_vp, _i] + [_vp] * 7 + [_q, _vp]
            L.pydyn_occ_free.restype = None
            L.pydyn_occ_free.argtypes = [_vp]
            L.pydyn_occ_regime.restype = _i
            L.pydyn_occ_regime.argtypes = [_vp, _i, _vp, _vp]
            L.pydyn_occ_put.restype = _i
            L.pydyn_occ_put.argtypes = [_vp, _i, _i, _vp, _vp, _vp]
            L.pydyn_occ_need.restype = None
            L.pydyn_occ_need.argtypes = [_vp, _vp]
            L.pydyn_occ_node.restype = None
            L.pydyn_occ_node.argtypes = [_vp, _i, _vp]
            L.pydyn_occ_get.restype = None
            L.pydyn_occ_get.argtypes = [_vp, _i, _vp, _vp, _vp]
            L.pydyn_occ_find.restype = _i
            L.pydyn_occ_find.argtypes = [_vp, _vp, _i]
            L.pydyn_occ_simulate.restype = _i
            L.pydyn_occ_simulate.argtypes = [_vp, _vp, _i, _vp, _vp, _i, _i, _vp, _vp, _i] + [_vp] * 10
            L.pydyn_occ_linear.restype = None
            L.pydyn_occ_linear.argtypes = [_vp, _i, _vp, _vp, _i, _vp]
        _ready[0] = L or False
    return _ready[0] or None


# ---------------------------------------------------------------------------------------------- the conditions as programs
class _Untranslatable(Exception):
    pass


_BIN = {ast.Add: 2, ast.Sub: 3, ast.Mult: 4, ast.Div: 5}
_CMP = {"<": 1, ">": 2, "<=": 3, ">=": 4}


def _program(src, cols):
    """Postfix program ``[(op, column, constant code)]`` of a translated expression; constants are compiled Python expressions of
    ``params`` and ``ss`` (everything without an endogenous variable is one constant, evaluated as Python evaluates it)."""
    tree = ast.parse(src.strip(), mode="eval").body
    out = []

    def has_z(node):
        return any(isinstance(x, ast.Name) and x.id == "z" for x in ast.walk(node))

    def visit(node):
        if not has_z(node):
            out.append((1, 0, compile(ast.Expression(node), "<occbin>", "eval")))
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            j = node.slice.elts[1].value
            if j not in cols:
                cols.append(j)
            out.append((0, cols.index(j), None))
        elif isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            visit(node.left)
            visit(node.right)
            out.append((_BIN[type(node.op)], 0, None))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            visit(node.operand)
            out.append((6, 0, None))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            visit(node.operand)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "abs" and len(node.args) == 1:
            visit(node.args[0])
            out.append((7, 0, None))
        else:
            raise _Untranslatable(src)
    visit(tree)
    return out


def _programs(model):
    """``(columns, programs, constants, comparisons)`` of the model's constraints, or None; kept with the model."""
    from .occbin import _split_comparison
    key = tuple((c["bind"], c.get("relax") or None, c.get("error_bind") or None, c.get("error_relax") or None) for c in model.occbin_constraints)
    kept = model.__dict__.setdefault("_occbin_programs", {})
    if key in kept:
        return kept[key]

    def resolve(name, shift):
        if name in model._ie:
            if shift:
                raise _Untranslatable(name)
            return f"z[:, {model._ie[name]}]"
        return f"params[{model._ip[name]}]" if name in model._ip else None
    tr = Translator(resolve, steady=lambda v: f"ss[{model._ie[v]}]", shiftable=set(model._ie))
    cols, prog, consts, ops = [], [], [], []
    try:
        if len(key) > KMAX:
            raise _Untranslatable
        for bind, relax, eb, er in key:
            b, r = _split_comparison(bind), _split_comparison(relax) if relax else None
            if b is None or (relax and r is None):
                raise _Untranslatable
            for src in (b[0], b[2], r and r[0], r and r[2], eb, er):
                p = _program(tr(src), cols) if src else []
                prog.append(len(p))
                for op, a, c in p:
                    prog += [op, a, len(consts)]
                    if op == 1:
                        consts.append(c)
            ops += [_CMP[b[1]], _CMP[r[1]] if r else 0]
        out = (np.array(cols, np.int32), np.array(prog, np.int32), consts, np.array(ops, np.int32)) if cols else None
    except (_Untranslatable, SyntaxError, KeyError, ValueError, AttributeError, NotImplementedError):
        out = None
    kept[key] = out
    return out


# ---------------------------------------------------------------------------------------------- one parameter vector
class _Opt(ctypes.Structure):
    _fields_ = [(k, _i) for k in ("maxit", "check_ahead", "has_max", "max_check", "curb", "periodic", "threshold", "strict",
                                  "reset_ahead", "reset_regime", "truncation", "pad")]


class GiveUp(Exception):
    """The Python code has to run."""


class Core:
    """The compiled solver of one :class:`pydyn.occbin.Occbin`: rules and regimes are nodes of its trie (0: the reference regime)."""

    def __init__(self, ob, exact, L, prog):
        self.ob, self.L, self.exact = ob, L, exact
        cv, code, consts, ops = prog
        n, nx, k = ob.n, ob.n_exo, ob.k
        ns = dict(NAMESPACE, params=ob.params, ss=ob.ys)
        cst = np.array([float(eval(c, ns)) for c in consts], float)            # noqa: S307 - model expression
        lagged = np.asarray(ob.model.lead_lag_incidence)[:, 0] > 0
        s = np.flatnonzero(lagged | (ob.P != 0).any(axis=0)).astype(np.int32)
        self._cb = _numpy_scalar
        ys = np.ascontiguousarray(ob.ys, float)
        a = _ck._addr
        self.h = L.pydyn_occ_new(n, nx, k, int(exact), len(s), s.ctypes.data, len(cv), cv.ctypes.data, ob.P.ctypes.data, ob.Q.ctypes.data,
                                 a(ys), code.ctypes.data, cst.ctypes.data, ops.ctypes.data, int(ob.rule_memo_bytes),
                                 ctypes.cast(self._cb, _vp))
        self._keep, self._rules, self._regimes, self._nodes = {}, {0: (ob.P, ob.Q, np.zeros(n))}, {0: (((0,), (1,)),) * k}, {}
        self._nodes[self._regimes[0]] = 0

    def __del__(self):
        if getattr(self, "h", None):
            self.L.pydyn_occ_free(self.h)
            self.h = None

    def need(self, status):
        """What a kernel call asked for with a negative status; afterwards the call is made again."""
        ob = self.ob
        if status == GIVE_UP:
            raise GiveUp
        w = (_i * 2)()
        self.L.pydyn_occ_need(self.h, w)
        parent, code = w[0], w[1]
        mats = ob.regime_matrices(tuple(bool(code >> j & 1) for j in range(ob.k)))
        if status == NEED_REG:
            D = np.ascontiguousarray(mats[4], float)
            st = [x // 8 for M in mats[:4] for x in M.strides]
            if any(x <= 0 for x in st) or any(M.dtype != np.float64 or not M.flags.aligned for M in mats[:4]):
                raise GiveUp
            p = (_vp * 5)(*[M.__array_interface__["data"][0] for M in mats[:4]], D.ctypes.data)
            self._keep[code] = (mats, D)
            if self.L.pydyn_occ_regime(self.h, code, p, (_q * 8)(*st)):
                raise GiveUp
            return
        from .occbin import _regime_solve
        C, B, A, J, D = mats
        T_next, _, C_next = self.rule(parent)
        n = ob.n
        sol = _regime_solve(-(B + A @ T_next), np.column_stack([C, J, A @ C_next + D]))
        T, R, c = np.ascontiguousarray(sol[:, :n]), np.ascontiguousarray(sol[:, n:n + ob.n_exo]), sol[:, -1].copy()
        if self.L.pydyn_occ_put(self.h, parent, code, T.ctypes.data, R.ctypes.data, c.ctypes.data) < 0:
            raise GiveUp

    def rule(self, node):
        """(T, R, C) of a node (shared arrays: do not modify them)."""
        got = self._rules.get(node)
        if got is None:
            ob = self.ob
            T, R, c = np.empty((ob.n, ob.n)), np.empty((ob.n, ob.n_exo)), np.empty(ob.n)
            self.L.pydyn_occ_get(self.h, node, T.ctypes.data, R.ctypes.data, c.ctypes.data)
            got = self._rules[node] = (T, R, c)
        return got

    def regime(self, node):
        """The regime of a node, as ``occbin_filter.as_regime``."""
        got = self._regimes.get(node)
        if got is None:
            codes, w, v = [], (_i * 3)(), node
            while v:
                self.L.pydyn_occ_node(self.h, v, w)
                codes.append(w[1])
                v = w[0]
            out = []
            for j in range(self.ob.k):
                reg, start = [], []
                for t, c in enumerate(codes + [0]):
                    b = c >> j & 1
                    if not reg or b != reg[-1]:
                        reg.append(b)
                        start.append(t + 1)
                out.append((tuple(reg), tuple(start)))
            got = self._regimes[node] = tuple(out)
            self._nodes[got] = node
        return got

    def node(self, regime):
        """The node of a regime (one ``(regimes, starts)`` pair per constraint, as ``init_regime``); GiveUp when the last regime binds."""
        key = tuple((tuple(int(x) for x in r), tuple(int(x) for x in s)) for r, s in regime)
        got = self._nodes.get(key)
        if got is None:
            if len(key) != self.ob.k or any(r[-1] or len(r) != len(s) or s[0] != 1 or any(b <= a for a, b in zip(s, s[1:])) for r, s in key):
                raise GiveUp
            T = max(s[-1] for _, s in key)
            ind = np.zeros(T, np.uint8)
            for j, (r, s) in enumerate(key):
                for i in range(len(r) - 1):
                    if r[i]:
                        ind[s[i] - 1:s[i + 1] - 1] |= 1 << j
            while (got := self.L.pydyn_occ_find(self.h, ind.ctypes.data, T)) < 0:
                self.need(got)
            self._nodes[key] = got
        return got

    def simulate(self, shocks, init, n_periods, opt, init_regime, bi):
        """``Occbin.simulate`` after its preparations: ``(status, failing period, dict)``; ``shocks`` (S, n_exo), ``bi`` the given
        ``init_binding_indicator``."""
        ob, L = self.ob, self.L
        S, M = shocks.shape[0], opt.maxit
        guess = np.array([self.node(g) for g in (init_regime or [])[:S]], np.int32)
        code = (bi @ (1 << np.arange(ob.k))).astype(np.uint8) if len(bi) else np.zeros(1, np.uint8)
        n0 = max(opt.check_ahead, n_periods - S)
        if len(bi) > n0 + 1:
            raise GiveUp
        ints = np.zeros((4, S), np.int32)
        per = np.zeros(S, np.uint8)
        err, nviol, viol = np.full((S, M), np.nan), np.zeros((S, M)), np.zeros((S, M), np.uint8)
        z = np.empty((n_periods, ob.n))
        shocks, init = np.ascontiguousarray(shocks, float), np.ascontiguousarray(init, float)
        fail = _i(0)
        a = [x.ctypes.data for x in (shocks, init, guess, code, ints, per, err, nviol, viol, z)]
        while True:
            st = L.pydyn_occ_simulate(self.h, ctypes.byref(opt), S, a[0], a[1], n_periods, len(guess), a[2], a[3], len(code), a[4],
                                      a[4] + 4 * S, a[4] + 8 * S, a[5], a[4] + 12 * S, a[6], a[7], a[8], a[9], ctypes.byref(fail))
            if st >= 0:
                break
            self.need(st)
        return st, fail.value, dict(hist=ints[0].tolist(), rule=ints[1].tolist(), iters=ints[2].tolist(), selected=ints[3].tolist(), periodic=per,
                                    err=err, nviol=nviol, viol=viol, piecewise=z)

    def linear(self, shocks, init, n_periods):
        shocks, init = np.ascontiguousarray(shocks, float), np.ascontiguousarray(init, float)
        out = np.empty((n_periods, self.ob.n))
        self.L.pydyn_occ_linear(self.h, shocks.shape[0], shocks.ctypes.data, init.ctypes.data, n_periods, out.ctypes.data)
        return out


def core(ob):
    """The :class:`Core` of ``ob`` for the present mode, or None."""
    exact = not _rl.regroup()
    kept = ob.__dict__.setdefault("_occ_cores", {})
    if exact in kept and ob.rule_memo_bytes == ob._memo_default:
        return kept[exact]
    out = None
    L = _library() if os.environ.get("PYDYN_OCCBIN_KERNEL", "1") != "0" else None
    if (L is not None and ob.rule_memo_bytes == ob._memo_default and 2 <= ob.n <= 256 and ob.n_exo >= 1
            and all(x.dtype == np.float64 and x.flags.c_contiguous and x.flags.aligned for x in (ob.P, ob.Q)) and np.isfinite(ob.P).all()):
        prog = _programs(ob.model)
        if prog is not None:
            out = Core(ob, exact, L, prog)
    kept[exact] = out
    return out
