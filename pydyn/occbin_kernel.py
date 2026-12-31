# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""Python side of ``_ckernels/occbin.c``: OccBin's piecewise-linear solver and its two filters, compiled.

``core(ob)`` gives the :class:`Core` of an :class:`pydyn.occbin.Occbin`, or None when the Python code has to run (no compiler, more than
three constraints, a condition with functions of the endogenous variables, ``rule_memo_bytes = 0``).  The Python code in ``occbin.py`` and
``occbin_filter.py`` is the definition.  In Octave mode and with ``PYDYN_REGROUP=0`` the results are its results bit for bit; otherwise
(``reflapack.regroup()``) the sums over the endogenous variables leave out the columns of the decision rule that are zero, and the
constraints beyond the last binding period come from one matrix product: last digits differ (tests/test_occbin_kernel.py)."""
from __future__ import annotations

import ast
import ctypes
import os
import weakref

import numpy as np

from . import _ckernel as _ck
from . import reflapack as _rl
from .expr import NAMESPACE, Translator

_i, _d, _vp, _q = ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_int64
CALLBACK = ctypes.CFUNCTYPE(None, _i, ctypes.POINTER(_d))
KMAX = 3
NEED_REG, NEED_RULE, GIVE_UP, EXPLODED = -1, -2, -3, -4
_ready = [None]


@CALLBACK
def _numpy_scalar(what, x):
    """numpy's ``log`` of a scalar (not the C library's), and ``_engine``'s value of several likelihoods."""
    if what == 0:
        x[0] = float(np.log(np.float64(x[0])))
    else:
        lv = np.array([x[i] for i in range(what)])
        mn = lv.min()
        x[0] = float(-2 * np.log(np.sum(np.exp(-(lv - mn) / 2))) + mn)


def _library():
    if _ready[0] is None:
        L = _ck.lib()
        if L is not None:
            B = _ck._numpy_blas()
            L.pydyn_occ_set.restype = None
            L.pydyn_occ_set.argtypes = [_vp] * 3
            L.pydyn_occ_set(ctypes.cast(B.scipy_dgesv_64_, _vp), ctypes.cast(B.scipy_dgetrf_64_, _vp), ctypes.cast(B.scipy_dtrsm_64_, _vp) if hasattr(B, "scipy_dtrsm_64_") else None)
            L.pydyn_occ_new.restype = _vp
            L.pydyn_occ_new.argtypes = [_i] * 5 + [_vp, _i, _vp, _i] + [_vp] * 7 + [_q, _vp]
            L.pydyn_occ_free.restype = None
            L.pydyn_occ_free.argtypes = [_vp]
            L.pydyn_occ_regime.restype = _i
            L.pydyn_occ_regime.argtypes = [_vp, _i, _vp, _vp]
            L.pydyn_occ_put.restype = _i
            L.pydyn_occ_put.argtypes = [_vp, _i, _i, _vp, _vp, _vp]
            L.pydyn_occ_need.restype = None
            L.pydyn_occ_need.argtypes = [_vp, _vp]
            L.pydyn_occ_map.restype = L.pydyn_occ_len.restype = _i
            L.pydyn_occ_map.argtypes = [_vp, _i, _vp]
            L.pydyn_occ_len.argtypes = [_vp, _i]
            L.pydyn_occ_get.restype = None
            L.pydyn_occ_get.argtypes = [_vp, _i, _vp, _vp, _vp]
            L.pydyn_occ_ensure.restype = _i
            L.pydyn_occ_ensure.argtypes = [_vp, _i]
            L.pydyn_occ_limit.restype = L.pydyn_occ_store.restype = None
            L.pydyn_occ_limit.argtypes = [_vp, _q]
            L.pydyn_occ_store.argtypes = [_vp, _vp]
            L.pydyn_occ_largest.restype = L.pydyn_occ_exploded.restype = None
            L.pydyn_occ_largest.argtypes = [_vp, _d]
            L.pydyn_occ_exploded.argtypes = [_vp, _i, _i]
            L.pydyn_occ_find.restype = _i
            L.pydyn_occ_find.argtypes = [_vp, _vp, _i]
            L.pydyn_occ_simulate.restype = _i
            L.pydyn_occ_simulate.argtypes = [_vp, _vp, _i, _vp, _vp, _i, _i, _vp, _vp, _i] + [_vp] * 10
            L.pydyn_occ_pkf.restype = L.pydyn_occ_ivf.restype = _i
            L.pydyn_occ_pkf.argtypes = [_vp, _vp, _i, _vp, _vp]
            L.pydyn_occ_ivf.argtypes = [_vp, _vp, _i, _vp, _vp, _vp]
            L.pydyn_occ_particles.restype = L.pydyn_occ_slice.restype = _i
            L.pydyn_occ_particles.argtypes = [_vp, _vp, _vp, _i] + [_vp] * 7
            L.pydyn_occ_slice.argtypes = [_vp, _vp, _vp, _vp, _vp, _i, _vp, _vp]
            L.pydyn_occ_uni_fwd.restype = L.pydyn_occ_uni_bwd.restype = None
            L.pydyn_occ_uni_fwd.argtypes = [_i] * 4 + [_vp] * 4 + [_d] + [_vp] * 13
            L.pydyn_occ_uni_bwd.argtypes = [_i] * 4 + [_vp] * 2 + [_d] + [_vp] * 3 + [_i] + [_vp] * 9
            L.pydyn_occ_violations.restype = None
            L.pydyn_occ_violations.argtypes = [_vp, _i, _i, _i] + [_vp] * 6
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
                                  "reset_ahead", "reset_regime", "truncation", "flags")]


class GiveUp(Exception):
    """The Python code has to run; the text: why, where the user can know or change something."""


class Core:
    """The compiled solver of one :class:`pydyn.occbin.Occbin`: rules and regimes are nodes of its trie (0: the reference regime).

    The Occbin object keeps its cores; a core knows its Occbin through a weak reference only, so that both, and the C memory, go with the
    last reference to the Occbin and not when Python's collector runs.  Whoever keeps a core has to keep the Occbin too."""

    def __init__(self, ob, exact, L, prog):
        self._ob, self.L, self.exact = weakref.ref(ob), L, exact
        cv, code, consts, ops = prog
        n, nx, k = ob.n, ob.n_exo, ob.k
        ns = dict(NAMESPACE, params=ob.params, ss=ob.ys)
        cst = np.array([float(eval(c, ns)) for c in consts], float)            # noqa: S307 - model expression
        lagged = np.asarray(ob.model.lead_lag_incidence)[:, 0] > 0
        self.states = s = np.flatnonzero(lagged | (ob.P != 0).any(axis=0)).astype(np.int32)
        leads = np.flatnonzero((np.asarray(ob.model.lead_lag_incidence)[:, 2:] > 0).any(axis=1)).astype(np.int32)
        self._cb, self.program = _numpy_scalar, (code, cst, ops)
        ys = np.ascontiguousarray(ob.ys, float)
        a = _ck._addr
        self.h = L.pydyn_occ_new(n, nx, k, int(exact), len(s), s.ctypes.data, len(cv), cv.ctypes.data, len(leads), leads.ctypes.data, ob.P.ctypes.data, ob.Q.ctypes.data,
                                 a(ys), code.ctypes.data, cst.ctypes.data, ops.ctypes.data, ob.memo_limit,
                                 ctypes.cast(self._cb, _vp))
        L.pydyn_occ_largest(self.h, 1e10 if ob.rule_limit is None else min(1e10, ob.max_rule_size))
        self._keep, self._rules, self._regimes, self._nodes = {}, {0: (ob.P, ob.Q, np.zeros(n))}, {0: (((0,), (1,)),) * k}, {}
        self._nodes[self._regimes[0]] = 0

    def __del__(self):
        if getattr(self, "h", None):
            self.L.pydyn_occ_free(self.h)
            self.h = None

    @property
    def ob(self):
        ob = self._ob()
        if ob is None:
            raise ReferenceError("the Occbin object of this compiled solver is gone")
        return ob

    def store(self):
        """The store of the rules: ``nodes``, ``trims`` (times it was emptied), ``bytes`` now and at most."""
        w = (_q * 4)()
        self.L.pydyn_occ_store(self.h, w)
        return dict(nodes=w[0], trims=w[1], bytes=w[2], most=w[3])

    def begin(self):
        """A new call starts: rules that an earlier one had from Python may go.  ``Occbin.rule_memo_bytes`` is the limit of this store and
        that of ``Occbin.rules`` together: here what the latter leaves, but it leaves half at least."""
        ob = self.ob
        limit, other = ob.memo_limit, ob.__dict__.get("_rule_bytes", 0)
        if other > limit // 2:
            ob._empty_rules()
            other = 0
        self.L.pydyn_occ_limit(self.h, limit - other)

    def leave(self, limit):
        """Half of ``limit`` is free for the store of ``Occbin.rules`` afterwards; the bytes held here."""
        if self.store()["bytes"] > limit // 2:
            self.L.pydyn_occ_limit(self.h, 0)
        return self.store()["bytes"]

    def need(self, status):
        """What a kernel call asked for with a negative status; afterwards the call is made again."""
        ob = self.ob
        if status == GIVE_UP:
            raise GiveUp
        if status == EXPLODED:                           # a given regime
            ob.rule_too_large()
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
        from .occbin import OccbinExplosionError
        n = ob.n
        try:
            sol = ob.solve_rule(mats, self.rule(parent), self.L.pydyn_occ_len(self.h, parent) + 1)
        except OccbinExplosionError:                     # the kernel goes on with the next guess, or returns the code 314
            self.L.pydyn_occ_exploded(self.h, parent, code)
            return
        T, R, c = np.ascontiguousarray(sol[:, :n]), np.ascontiguousarray(sol[:, n:n + ob.n_exo]), sol[:, -1].copy()
        if self.L.pydyn_occ_put(self.h, parent, code, T.ctypes.data, R.ctypes.data, c.ctypes.data) < 0:
            raise GiveUp

    def rule(self, node):
        """(T, R, C) of a node (shared arrays: do not modify them)."""
        got = self._rules.get(node)
        if got is None:
            ob = self.ob
            while (st := self.L.pydyn_occ_ensure(self.h, node)) < 0:
                self.need(st)
            T, R, c = np.empty((ob.n, ob.n)), np.empty((ob.n, ob.n_exo)), np.empty(ob.n)
            self.L.pydyn_occ_get(self.h, node, T.ctypes.data, R.ctypes.data, c.ctypes.data)
            got = self._rules[node] = (T, R, c)
        return got

    def regime(self, node):
        """The regime of a node, as ``occbin_filter.as_regime``."""
        got = self._regimes.get(node)
        if got is None:
            w = (_i * (self.ob.k * (2 * self.L.pydyn_occ_len(self.h, node) + 3)))()
            v = w[:self.L.pydyn_occ_map(self.h, node, w)]
            out, i = [], 0
            for _ in range(self.ob.k):
                e = i + 1 + 2 * v[i]
                out.append((tuple(v[i + 1:e:2]), tuple(v[i + 2:e:2])))
                i = e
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
        self.begin()
        a = [x.ctypes.data for x in (shocks, init, guess, code, ints, per, err, nviol, viol, z)]
        while True:
            st = L.pydyn_occ_simulate(self.h, ctypes.byref(opt), S, a[0], a[1], n_periods, len(guess), a[2], a[3], len(code), a[4],
                                      a[4] + 4 * S, a[4] + 8 * S, a[5], a[4] + 12 * S, a[6], a[7], a[8], a[9], ctypes.byref(fail))
            if st >= 0:
                break
            self.need(st)
        curb_note(self, opt.curb)
        return st, fail.value, dict(hist=ints[0].tolist(), rule=ints[1].tolist(), iters=ints[2].tolist(), selected=ints[3].tolist(), periodic=per,
                                    err=err, nviol=nviol, viol=viol, piecewise=z)

    def violations(self, Z, pcv, cv):
        """``HigherOrderRegime._viol_many`` (the same bits), or None: ``Z`` (P, N, n_c) guesses, ``pcv`` (P, N, k) paths of the variables ``cv``."""
        at = {int(v): i for i, v in enumerate(cv)}
        cols = _programs(self.ob.model)[0]
        if any(int(c) not in at for c in cols):
            return None
        P, N, k = pcv.shape
        m = np.array([at[int(c)] for c in cols], np.int32)
        pcv, ys, Z = np.ascontiguousarray(pcv, float), np.ascontiguousarray(self.ob.ys[cv], float), np.ascontiguousarray(Z, bool)
        vb, vr = np.empty(Z.shape, bool), np.empty(Z.shape, bool)
        self.L.pydyn_occ_violations(self.h, P, N, k, *[x.ctypes.data for x in (pcv, ys, m, Z, vb, vr)])
        return vb, vr

    def linear(self, shocks, init, n_periods):
        shocks, init = np.ascontiguousarray(shocks, float), np.ascontiguousarray(init, float)
        out = np.empty((n_periods, self.ob.n))
        self.L.pydyn_occ_linear(self.h, shocks.shape[0], shocks.ctypes.data, init.ctypes.data, n_periods, out.ctypes.data)
        return out


def core(ob):
    """The :class:`Core` of ``ob`` for the present mode, or None."""
    exact = not _rl.regroup()
    if not hasattr(ob, "memo_limit") or ob.memo_limit <= 0:  # another class than occbin.Occbin; no memo
        return None
    ob = ob.itself                                           # (the solvers that an Occbin keeps have a weak proxy of it)
    kept = ob.__dict__.setdefault("_occ_cores", {})
    if exact in kept:
        return kept[exact]
    out = None
    L = _library() if os.environ.get("PYDYN_OCCBIN_KERNEL", "1") != "0" else None
    if (L is not None and 2 <= ob.n <= 256 and ob.n_exo >= 1
            and all(x.dtype == np.float64 and x.flags.c_contiguous and x.flags.aligned for x in (ob.P, ob.Q)) and np.isfinite(ob.P).all()):
        prog = _programs(ob.model)
        if prog is not None:
            out = Core(ob, exact, L, prog)
    kept[exact] = out
    return out


def why_not(ob) -> str:
    """In words, why :func:`core` gives None for ``ob``."""
    if _library() is None:
        return "the compiled kernels are not available"
    if os.environ.get("PYDYN_OCCBIN_KERNEL", "1") == "0":
        return "PYDYN_OCCBIN_KERNEL=0"
    if not hasattr(ob, "memo_limit") or ob.memo_limit <= 0:
        return "rule_memo_bytes = 0"
    if ob.n > 256:
        return f"{ob.n} variables; the limit is 256"
    if len(ob.model.occbin_constraints) > KMAX:
        return f"{len(ob.model.occbin_constraints)} constraints; the limit is {KMAX}"
    if _programs(ob.model) is None:
        return "a bind or relax condition uses a function (such as exp or log) of a variable, which the compiled code does not know"
    return "the decision rules are not finite"


# ---------------------------------------------------------------------------------------------- the filters
def curb_option(ob, on):
    """``curb`` of the kernel's options: 0 off, 1 the corrected rule, 2 Dynare's (occbin-curb-retrench-rounding)."""
    return 0 if not on else 2 if getattr(ob.model, "_replicate_dynare_bugs", False) else 1


def curb_note(core, curb):
    """After a compiled run: warn if the two rules have released different periods in it."""
    if curb:
        hit = _i.in_dll(core.L, "pydyn_occ_curb_hit")
        if hit.value:
            hit.value = 0
            from .dynare_bugs import dynare_bug
            dynare_bug("occbin-curb-retrench-rounding", curb == 2, core.ob.model)


def _options(sim, ob):
    """``occbin_filter._sim_kwargs`` as the kernel's options."""
    mx = sim["max_check_ahead_periods"]
    has_max = bool(np.isfinite(mx))
    if sim["maxit"] < 2 or has_max and mx < 1 or sim["reset_regime_in_new_period"]:
        raise GiveUp("simul.reset_regime_in_new_period is on" if sim["reset_regime_in_new_period"] else "maxit or max_check_ahead_periods is very small")   # (options under which the regime one period later is not the shifted one)
    return _Opt(int(sim["maxit"]), int(sim["check_ahead_periods"]), int(has_max), int(mx) if has_max else 0, curb_option(ob, sim["curb_retrench"]), int(sim["periodic_solution"]),
                int(sim["periodic_solution_threshold"]), int(sim["periodic_solution_strict"]), 0, 0, 1, 0)


class _Pkf(ctypes.Structure):
    _fields_ = ([(k, _i) for k in ("mm", "pp", "last", "periods", "maxiter", "first_binding", "n_extra", "brute", "brute_extra", "periodic", "uni", "check_inf", "rescale", "one_state")] + [("sim", _Opt)]
                + [(k, _vp) for k in ("r", "z", "nd", "di", "Z", "H", "Q", "Y", "T0", "R0", "ainit", "Pinit", "lik", "a0", "a1", "aK", "P0", "P1",
                                      "vv", "TT", "RR", "CC", "Fi", "Ki", "reg", "trip", "cyc")] + [("log2pi", _d), ("tol", _d), ("tie", _d)]
                + [(k, _i) for k in ("guess", "relax", "relax_tol", "predicted")])


def _observed(data_index, last, pp):
    """The observed series of every period: their number, and the list (last x pp)."""
    nd, di = np.zeros(last, np.int32), np.zeros((last, pp), np.int32)
    for t, d in enumerate(data_index[:last]):
        nd[t] = len(d)
        di[t, :len(d)] = d
    return nd, di


class Pkf:
    """The periods of ``occbin_filter._pkf_forward`` (occbin from the first period on)."""

    def __init__(self, ctx, Y, data_index, ainit, Pinit, regimes, out, univariate, check_inf, trace=None):
        from .occbin_filter import LOG2PI
        o = ctx.o
        self.ob = ctx.ob                                 # (the core does not keep it)
        self.core = core(ctx.ob)
        predicted = not univariate and not o["likelihood.use_updated_regime"]
        if self.core is None:
            raise GiveUp(why_not(ctx.ob))
        for k in ("IF_likelihood", "loss_function_regime_guess"):
            if o["likelihood." + k] and not (univariate and k == "IF_likelihood"):
                raise GiveUp(f"likelihood.{k} is on")
        if predicted and self.core.exact:
            raise GiveUp("likelihood.use_updated_regime is off, in Octave mode")
        if predicted and o["filter.guess_regime"]:
            raise GiveUp("likelihood.use_updated_regime is off and filter.guess_regime is on")
        pp, last = Y.shape
        too_large = pp > 32 if univariate else not self.core.exact and (pp > 32 or ctx.nexo > 64)
        if too_large:                        # occbin.c: OBS and the shocks of the fast update
            from .dynare_bugs import warn_outer
            warn_outer(f"the compiled OccBin filter does not take a model of this size ({pp} observed series, {ctx.nexo} "
                       f"shocks; its limits are {'32 series' if univariate else '32 series and 64 shocks'}), "
                       "so the filter runs in Python: the same results, much more slowly.", UserWarning)
            raise GiveUp(f"the model is too large for it ({pp} observed series, {ctx.nexo} shocks)")
        nd, di = _observed(data_index, last, pp)
        z = np.argmax(ctx.Z != 0, axis=1).astype(np.int32)
        sel = np.zeros_like(ctx.Z)
        sel[np.arange(pp), z] = 1.0
        if not np.array_equal(sel, ctx.Z):
            raise GiveUp
        mats = [_ck._contiguous(x) for x in (ctx.Z, ctx.H, ctx.Q, Y, ctx.T0, ctx.R0, ainit, Pinit)]
        if not (ctx.T0.flags.c_contiguous and ctx.R0.flags.c_contiguous and ctx.Q.flags.c_contiguous):
            raise GiveUp
        cyc = out["cyc"]                                   # 1 in the periods whose regime search cycled (int32)
        out = [out[k] for k in ("lik", "a0", "a1", "aK", "P0", "P1", "vv", "TT", "RR", "CC", "Fi", "Ki")]
        self.last, self.regimes = last, regimes
        self.reg = np.zeros(last + 3, np.int32)
        self.trace, self.trip = trace, np.zeros((last, 4), np.int32)        # trace: what the particle filter needs (occbin_filter._Trace)
        for i, g in enumerate(regimes):
            if g is not ctx.base:
                self.reg[i] = self.core.node(g)
        ints = [ctx.r.astype(np.int32), z, nd, di]
        self.keep = (ints, mats, out, cyc)
        self.cyc = cyc
        self.c = _Pkf(ctx.mm, pp, last, int(ctx.sim["periods"]), int(o["likelihood.max_number_of_iterations"]),
                      int(o["likelihood.first_period_binding_regime_allowed"]),
                      int(o["likelihood.number_of_initial_periods_with_extra_regime_guess"]), int(bool(o["likelihood.brute_force_regime_guess"])),
                      int(bool(o["likelihood.brute_force_extra_regime_guess"])), int(bool(o["filter.periodic_solution"])), int(univariate),
                      int(check_inf), int(bool(o.get("rescale_prediction_error_covariance", False))), int(ctx.one_state), _options(ctx.sim, ctx.ob),
                      *[x.ctypes.data for x in (*ints, *mats, *out, self.reg)],
                      None if trace is None else self.trip.ctypes.data, cyc.ctypes.data, float(LOG2PI), float(ctx.kalman_tol), float(ctx.tie),
                      int(bool(o["filter.guess_regime"])), int(bool(o["filter.use_relaxation"])), int(o["filter.use_relaxation_tol_period"]), int(predicted))
        self.next = 1

    def run(self, t):
        """Periods from ``t`` (1-based) on; the period Python has to do (last + 1: none).  ``regimes`` is brought up to date.  ``code``: the
        error code of that period, which is then final."""
        at, code = _i(t), _i(0)
        self.core.begin()
        self.start = self.next = t
        while (st := self.core.L.pydyn_occ_pkf(self.core.h, ctypes.byref(self.c), t, ctypes.byref(at), ctypes.byref(code))) < 0:
            t = self.next = at.value
            self.core.need(st)
        self.next, self.code = st, code.value
        curb_note(self.core, self.c.sim.curb)
        return self.stop()

    def stop(self):
        """The regimes of the periods done by the last call; the next period."""
        t, start = self.next, self.start
        if t > start:
            self.regimes[start - 1:t + 1] = [self.core.regime(i) for i in self.reg[start - 1:t + 1].tolist()]
            if self.trace is not None:
                for i in range(start - 1, t - 1):
                    a, b, c, node = self.trip[i].tolist()
                    self.trace[i] = (tuple(self.core.regime(j) for j in (a, b, c)), self.core.rule(node))
        return t

    def done(self, t):
        """After Python did period ``t``."""
        for i in range(t - 1, t + 2):
            self.reg[i] = self.core.node(self.regimes[i])
        self.next = t + 1


class _Part(ctypes.Structure):
    _fields_ = [(k, _i) for k in ("guess", "g0", "g1", "i")] + [(k, _vp) for k in ("T2", "R2", "C2")]


class _Slice(ctypes.Structure):
    _fields_ = ([(k, _i) for k in ("ns", "nn", "n", "nu")] + [(k, _vp) for k in ("B", "mean", "iS", "UR", "UN", "lb", "ub", "W", "u")]
                + [("ld", _d), ("tol", _d), ("x", _vp), ("f", _vp)])


class Particles:
    """The update of many known states in one period (``occbin_ppf._Updater``): conditional_data_density.m."""

    @staticmethod
    def shared(ctx, Y, data_index):
        """What all periods of a run share."""
        zero = dict.fromkeys(("lik", "a0", "a1", "aK", "P0", "P1", "vv", "TT", "RR", "CC", "Fi", "Ki"), np.zeros(max(Y.shape)))
        zero["cyc"] = np.zeros(Y.shape[1], np.int32)
        return Pkf(ctx, Y, data_index, np.zeros(ctx.mm), np.zeros((ctx.mm, ctx.mm)), [], zero, False, False)

    def __init__(self, shared, ctx, i, regime, regimes0, rule2):
        self.pkf = shared
        self.core = self.pkf.core
        self.nexo = ctx.nexo
        self.mats = [np.ascontiguousarray(x, float) for x in rule2]
        node = self.core.node
        self.part = _Part(node(regime), node(regimes0[0]), node(regimes0[1]), i, *[x.ctypes.data for x in self.mats])

    def run(self, yhat, out, number):
        """Fills ``out`` (a Sample); the particles that Python has to do."""
        L, core = self.core.L, self.core
        N, mm = yhat.shape[1], yhat.shape[0]
        y = np.ascontiguousarray(yhat.T)
        lik, reg, y11, eta = np.full(N, np.nan), np.zeros(N, np.int32), np.zeros((N, mm)), np.zeros((N, self.nexo))
        info, at = np.full(N, -1, np.int32), _i(0)
        core.begin()
        while (st := L.pydyn_occ_particles(core.h, ctypes.byref(self.pkf.c), ctypes.byref(self.part), N, y.ctypes.data, lik.ctypes.data, reg.ctypes.data,
                                           y11.ctypes.data, eta.ctypes.data, info.ctypes.data, ctypes.byref(at))) < 0:
            try:
                core.need(st)
            except GiveUp:
                info[at.value:] = -1
                break
        curb_note(core, self.pkf.c.sim.curb)
        ok = info == 0
        out.lik[ok], out.ok[ok], out.y11[:, ok], out.eta[:, ok] = lik[ok], True, y11[ok].T, eta[ok].T
        nodes, inv = np.unique(reg[ok], return_inverse=True)
        out.gid[ok] = np.array([number(core.regime(int(j))) for j in nodes], int)[inv] if len(nodes) else 0
        return np.flatnonzero(info == -1).tolist()

    def slices(self, x0, n, lb, ub, W, B, mean, ld, iS, UR, UN, tol, rng, X, F, start=0):
        """``n`` iterations of the slice sampler from iteration ``start``; the number done.  ``rng`` moves on by the numbers used."""
        core, L = self.core, self.core.L
        ns = len(x0)
        x, f = np.empty((n, ns)), np.empty(n)
        a = [np.ascontiguousarray(v, float) for v in (B, mean, iS, UR, UN, lb, ub, W, x0)]
        done, need, used = start, _i(0), _i(0)
        core.begin()
        last = a[8]
        size = 64 * ns * 8
        while done < n:
            state = rng.u.mark()
            u = rng.u.uniforms(size)
            s = _Slice(ns, UN.shape[1], n, size, *[v.ctypes.data for v in a[:8]], u.ctypes.data, float(ld), float(tol), x.ctypes.data, f.ctypes.data)
            used.value = 0
            k = L.pydyn_occ_slice(core.h, ctypes.byref(self.pkf.c), ctypes.byref(self.part), ctypes.byref(s), last.ctypes.data, done, ctypes.byref(used),
                                  ctypes.byref(need))
            rng.u.rewind(state)
            if used.value:
                rng.u.uniforms(used.value)
            moved, done = k > done, k
            if k:
                last = np.ascontiguousarray(x[k - 1]) if moved or k > start else last
            if need.value:
                try:
                    core.need(need.value)
                except GiveUp:
                    break
            elif not moved:
                break
        X[:, start:done], F[start:done] = x[start:done].T, f[start:done]
        return done


class _Ivf(ctypes.Structure):
    _fields_ = ([(k, _i) for k in ("T", "nobs", "periods", "itmax")] + [("sim", _Opt)] + [(k, _vp) for k in ("data", "oi", "ei")] + [("tolf", _d)]
                + [(k, _vp) for k in ("errs", "resids", "Emat", "state", "reg", "news", "jb", "q0", "Qm", "V0", "on")]
                + [("nr", _i), ("nw", _i)])


class Ivf:
    """The periods of ``occbin_filter.inversion_filter`` with OccBin's solver, or (``news``) with that of ``obc_filter``."""

    def __init__(self, ob, data, obs_idx, err_index, sim, tolf, itmax, out, news=None):
        self.ob = ob                                     # (the core does not keep it)
        self.core = core(ob)
        T, nobs = data.shape
        if self.core is None:
            raise GiveUp(why_not(ob))
        if not 1 <= nobs <= 32 or len(err_index) != nobs or len(obs_idx) != nobs:
            raise GiveUp(f"{nobs} observed series; the limit is 32")
        ints = [np.ascontiguousarray(x, np.int32) for x in (obs_idx, err_index)]
        data = _ck._contiguous(data)
        self.reg = np.zeros(T, np.int32)
        self.keep = (ints, data, out)
        self.c = _Ivf(T, nobs, int(sim["periods"]), int(itmax), _options(sim, ob), data.ctypes.data, *[x.ctypes.data for x in ints], float(tolf),
                      *[x.ctypes.data for x in (*out, self.reg)])
        self.news = None
        if news is not None:
            self._news(news, T)
        self.stopped = False                             # the kernel cannot go on: Python does the rest

    def _news(self, solver, T):
        from . import obc_filter as _nf
        from . import obc_kernel as _nk
        c = self.core
        nb = solver.news if type(solver) is _nf.LCPFilterSolver else solver.rb if type(solver) is _nf.RegimeFilterSolver else None
        if nb is None or c.exact or solver.selection != "occbin" or solver.formulation == "hybrid":
            raise GiveUp("Octave mode" if c.exact else "obc_selection other than 'occbin', or obc_formulation = 'hybrid'")
        if solver.formulation != "regime" and hasattr(nb, "Mo"):
            cache = nb.__dict__.setdefault("_ck_cache", {})
            s, Qm, q0 = _nk.lcp(nb.Mo, nb.n_c * nb.T, nb._mscale, cache), nb.Qm, nb.q0
            blocks = list(range(nb.n_c))
        else:
            s, Qm = _nk.regime(nb), np.vstack([nb.Am, nb._Bcv])
            q0 = np.concatenate([nb.a0, np.zeros(len(nb._Bcv))])
            blocks = [j for j, _ in nb.cols]
        n = self.core.ob.n
        if s is None or (Qm[:, :n][:, np.setdiff1d(np.arange(n), c.states)] != 0).any():
            raise GiveUp
        Qm = np.ascontiguousarray(np.hstack([Qm[:, c.states], Qm[:, n:]]).T)
        V0, q0 = np.ascontiguousarray(nb._V0.T), np.ascontiguousarray(q0, float)
        self.on = np.zeros((T, s.ns), np.uint8)
        self.news = (s, blocks, nb.T, Qm, V0, q0, {})
        f = self.c
        f.news, f.jb = s.h, None if s.jb is None else s.jb.ctypes.data
        f.q0, f.Qm, f.V0, f.on, f.nr, f.nw = q0.ctypes.data, Qm.ctypes.data, V0.ctypes.data, self.on.ctypes.data, s.nr, s.ns

    def _regime(self, t):
        """The regime of period ``t`` over the news horizon, as the solvers of ``obc_filter`` give it."""
        from .occbin import Occbin
        from .occbin_filter import as_regime
        _s, blocks, T, *_, kept = self.news
        key = self.on[t].tobytes()
        if key not in kept:
            k = self.core.ob.k
            z = np.zeros((k, T), int)
            for b, j in enumerate(blocks):
                z[j] |= self.on[t, b * T:(b + 1) * T] != 0
            kept[key] = as_regime([Occbin.map_regime(z[j]) for j in range(k)])
        return kept[key]

    def run(self, t, init, regimes):
        """Periods from ``t`` (0-based) on from the state ``init``: ``(period Python has to do, error code, its period)``; the regimes of the
        periods done are appended to ``regimes``."""
        at, code, start = _i(t), _i(0), t
        state = self.keep[2][3]
        init = np.ascontiguousarray(init, float)
        self.core.begin()
        while (st := self.core.L.pydyn_occ_ivf(self.core.h, ctypes.byref(self.c), t, init.ctypes.data, ctypes.byref(at), ctypes.byref(code))) < 0:
            t = at.value
            if t > start:
                init = state[t - 1]
            try:
                self.core.need(st)
            except GiveUp:
                st, self.stopped = t, True
                break
        curb_note(self.core, self.c.sim.curb)
        err = code.value
        n = st if not err else at.value + (err != 304)
        regimes += [self.core.regime(i) for i in self.reg[start:n].tolist()] if self.news is None else [self._regime(t) for t in range(start, n)]
        return st, err, at.value


def univariate_forward(ctx, Y, an, Pn, data_index, TT, RR, CC):
    """The periods of ``occbin_filter._tv_forward`` from the prediction ``an``, ``Pn`` for the first one, or None."""
    L = _library() if os.environ.get("PYDYN_OCCBIN_KERNEL", "1") != "0" else None
    pp, T = Y.shape
    mm, nx = ctx.mm, ctx.nexo
    if L is None or not (len(TT) > T and len(RR) > T and len(CC) > T) or T < 1:
        return None
    ins = [np.ascontiguousarray(x, float) for x in (Y, ctx.Z, ctx.H, ctx.Q)]
    seq = [np.ascontiguousarray(x, float) for x in (TT, RR, CC)]
    if seq[0].shape[1:] != (mm, mm) or seq[1].shape[1:] != (mm, nx) or seq[2].shape[1:] != (mm,) or min(mm, nx) < 1:
        return None
    nd, di = _observed(data_index, T, pp)
    out = [np.zeros((mm, T)), np.zeros((mm, T + 1)), np.zeros((T, mm, mm)), np.zeros((pp, T)), np.zeros((pp, T)), np.zeros((T, mm, pp))]
    an, Pn = np.array(an, float), np.array(Pn, float, order="C")
    L.pydyn_occ_uni_fwd(mm, pp, nx, T, *[x.ctypes.data for x in ins], float(ctx.kalman_tol), nd.ctypes.data, di.ctypes.data,
                        *[x.ctypes.data for x in seq], an.ctypes.data, Pn.ctypes.data, *[x.ctypes.data for x in out])
    return tuple(out)


def univariate_backward(ctx, a1, P1, v, Fi, Ki, TT, RR, data_index):
    """The loop of ``occbin_filter._univariate_backward`` without the uncertainty: ``(alphahat, etahat, r0)``, or None."""
    L = _library() if os.environ.get("PYDYN_OCCBIN_KERNEL", "1") != "0" else None
    mm, nx, T = ctx.mm, ctx.nexo, len(data_index)
    pp = v.shape[0]
    arrs = [np.ascontiguousarray(x, float) for x in (a1, P1, v, Fi, Ki, TT, RR)]
    if (L is None or min(mm, nx, T) < 1 or v.shape[1] != T or Fi.shape[1] != T or a1.shape[1] < T or any(len(x) < T for x in (P1, Ki, TT, RR))
            or P1.shape[1:] != (mm, mm) or Ki.shape[1:] != (mm, pp) or TT.shape[1:] != (mm, mm) or RR.shape[1:] != (mm, nx)):
        return None
    nd, di = _observed(data_index, T, pp)
    Z, Q = np.ascontiguousarray(ctx.Z, float), np.ascontiguousarray(ctx.Q, float)
    alpha, eta, r = np.empty((mm, T)), np.empty((nx, T)), np.zeros(mm)
    p = [x.ctypes.data for x in arrs]
    L.pydyn_occ_uni_bwd(mm, pp, nx, T, Z.ctypes.data, Q.ctypes.data, float(ctx.kalman_tol), nd.ctypes.data, di.ctypes.data, p[0], a1.shape[1], *p[1:],
                        alpha.ctypes.data, eta.ctypes.data, r.ctypes.data)
    return alpha, eta, r
