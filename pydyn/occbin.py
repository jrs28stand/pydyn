# This file is part of pydyn. It is a Python port of matlab/+occbin/{solve_one_constraint, solve_two_constraints,
# mkdatap_anticipated_dyn, mkdatap_anticipated_2constraints_dyn, map_regime, mkdata}.m from Dynare 7.2 (public domain:
# original authors Luca Guerrieri and Matteo Iacoviello, adapted by the Dynare Team), modified in 2026. The option
# handling (set_default_options.m, setup.m, solver.m), the IRF routine (irf.m) and the constraint-error defaults
# (preprocessor ComputingTasks.cc, occbin_difference) follow Dynare Team files released under GPL-3.0-or-later.
# Released under the GNU General Public License, version 3 or later; see LICENSE. No warranty.
"""Occasionally binding constraints: piecewise-linear solution (Guerrieri and Iacoviello, 2015).

Follows the algorithm of Dynare's ``occbin.solve_one_constraint`` / ``solve_two_constraints``:
for each period in which an unanticipated shock arrives, guess the periods in which each
constraint binds, build the implied time-varying decision rules by backward recursion from the
reference-regime rule, simulate, check the constraints, and update the guess until it is verified.
"""
from __future__ import annotations

import functools
import operator
import warnings
import weakref
from dataclasses import dataclass, field

import numpy as np

from . import obc_options as _op
from .dynare_bugs import dynare_bug
from .expr import NAMESPACE, Translator, tokenize
from .perturbation import first_order
from .steady import steady_state




def with_moments(simulate):
    """``pydyn.obc_irf.with_moments``, imported on first use (``obc_irf`` imports this module)."""
    wrapped = None

    @functools.wraps(simulate)
    def call(self, *args, **kw):
        nonlocal wrapped
        if wrapped is None:
            from .obc_irf import with_moments as decorate
            wrapped = decorate(simulate)
        return wrapped(self, *args, **kw)
    return call


OBC_METHODS = ("occbin", "news")
OBC_SELECTIONS = ("occbin", "shortest", "longest", "min_wedge")


def canonical_obc(obc_method, obc_selection="occbin"):
    """``(method, selection)`` with the JDyn alias resolved: ``obc_method='minnorm'`` is ``'news'`` with
    ``obc_selection='min_wedge'`` (the smallest sum of squared wedges).  ``minnorm`` with another explicit selection
    (``'occbin'``, the default, counts as not given) is an error."""
    if obc_method == "minnorm":
        if obc_selection not in ("occbin", "min_wedge"):
            raise ValueError(f"obc_method='minnorm' is 'news' with obc_selection='min_wedge'; it cannot be combined "
                             f"with obc_selection={obc_selection!r}")
        return "news", "min_wedge"
    return obc_method, obc_selection


class OccbinError(Exception):
    """Failure of the OccBin solver. ``error_flag`` is Dynare's code: 310 (guesses alternate between
    two regimes and ``periodic_solution`` is off), 311 (no convergence within ``maxit``), 312 (a
    constraint still binds at the end of the check-ahead horizon: increase ``check_ahead_periods``),
    313 (infinite loop of regime guesses). ``period`` is the 1-based shock period that failed."""
    error_flag = 0

    def __init__(self, message="", error_flag=None, period=None):
        super().__init__(message)
        if error_flag is not None:
            self.error_flag = error_flag
        self.period = period


class OccbinPeriodicError(OccbinError):
    error_flag = 310


class OccbinMaxitError(OccbinError):
    error_flag = 311


class OccbinHorizonError(OccbinError):
    error_flag = 312


class OccbinLoopError(OccbinError):
    error_flag = 313


class OccbinExplosionError(OccbinError):
    """The decision rules of a regime guess explode: with the constraint in force for long, the backward recursion grows without limit.  An
    entry is above ``max_rule_size`` (options_.occbin.likelihood / smoother / simul.max_rule_size).  314 is pydyn's own code."""
    error_flag = 314


#: an entry of the rules of a regime guess above this ends the search from that guess (for models with larger rules in ordinary times: Occbin.rule_limit)
MAX_RULE_SIZE = 1e10


def check_rule_size(v, name="max_rule_size") -> float:
    try:
        x = float(np.ravel(np.asarray(v, float))[0])
    except (TypeError, ValueError, IndexError):
        x = np.nan
    if not x > 1:
        raise ValueError(f"{name} must be a number above 1 (Inf: no limit), not {v!r}")
    return x


def _solver_error(flag, period, maxit):
    """The exception of Dynare's error code ``flag`` in shock period ``period``."""
    cls, text = {
        310: (OccbinPeriodicError, "regime guesses alternate between two regimes (error 310); use periodic_solution=True to pick the guess "
                                   "with the smallest error"),
        311: (OccbinMaxitError, f"no convergence in {maxit} iterations (error 311)"),
        312: (OccbinHorizonError, "a constraint binds at the end of the horizon; increase check_ahead_periods (error 312)"),
        313: (OccbinLoopError, "regime guesses cycle without converging (error 313)"),
        314: (OccbinExplosionError, "the decision rules of a regime guess explode (error 314)")}[flag]
    return cls(f"period {period}: {text}", period=period)


@dataclass
class OccbinResult:
    piecewise: np.ndarray            # (periods, n_endo), levels
    linear: np.ndarray               # (periods, n_endo), levels, ignoring the constraints
    shocks: np.ndarray               # (n_shock_periods, n_exo)
    regime_history: list             # per shock period: [(regimes, starts) for each constraint], starts 1-based
    ys: np.ndarray
    iterations: list = field(default_factory=list)
    exo_pos: tuple = ()              # 0-based positions of the columns of ``shocks`` among the exogenous variables
    error_flag: int = 0              # always 0: failures raise OccbinError
    periodic: list = field(default_factory=list)   # per shock period: True if a periodic solution was selected
    diagnostics: list = field(default_factory=list)  # per shock period: dict(max_err, violates, n_viol, selected), per iteration
    moments: dict | None = None                       # obc_moments=True: pydyn.obc_irf.simulated_moments of ``piecewise``
    ss: list = field(default_factory=list)           # per shock period: (T, R, C) of y_t - ys = T (y_{t-1} - ys) + R u_t + C
                                                     # (Dynare's ss.T/R/C of occbin.solver; declaration order, R on all shocks)


def _regime_solve(A, b):
    """``A \\ b`` of a regime's rule.  A regime guess can make the system singular (two bounds on one variable both binding): Octave's
    ``\\`` then warns and returns the least-squares solution, and the solver goes on to reject or accept the guess."""
    try:
        x = np.linalg.solve(A, b)
        if not np.abs(x).max() > 1e10:
            return x
    except np.linalg.LinAlgError:
        x = None
    if not (np.isfinite(A).all() and np.isfinite(b).all()):
        return np.full(b.shape, np.nan) if x is None else x
    from . import reflapack
    if reflapack.available():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(reflapack.mldivide(A, b), float)
    if x is not None:
        return x
    from scipy import linalg
    return linalg.lstsq(A, b, cond=np.finfo(float).eps / 2, lapack_driver="gelsd")[0]


def _split_comparison(expr: str):
    """Split 'lhs < rhs' at the top-level comparison operator; returns (lhs, op, rhs) or None."""
    depth, pos = 0, 0
    toks = tokenize(expr)
    # recover character offsets by re-scanning
    idx = 0
    for _kind, val in toks:
        idx = expr.index(val, pos)
        if val == "(":
            depth += 1
        elif val == ")":
            depth -= 1
        elif depth == 0 and val in ("<", ">", "<=", ">="):
            return expr[:idx], val, expr[idx + len(val):]
        pos = idx + len(val)
    return None


def short_window_message(what, option, periods, detail):
    """The one message about a ``check_ahead_periods`` that is too short: the bound is checked in that many periods, and it binds after them."""
    from .dynare_bugs import warn_outer
    warn_outer(f"{what}: {option} = {int(periods)} is short. The bound is checked in that many periods ahead, and here it binds again after them: "
               f"{detail} The numbers are those of the short window; leave the option at 200 to have the bound respected everywhere", UserWarning,
               key="occbin-short-window " + what)


#: a side of a constraint counts as equal to the other within this distance, where that is asked for (``_keep_at_tie``)
TIE_BOUND = 1e-10


class Occbin:
    """Piecewise-linear solver for a model with an ``occbin_constraints`` block."""

    def __init__(self, model, params=None, qz_criterium=None):
        if not model.occbin_constraints:
            raise ValueError("model has no occbin_constraints block")
        self.model = m = model
        self.names = [c["name"] for c in m.occbin_constraints]
        self.k = len(self.names)
        self.switch = [m._ip[f"occbin_{nm}_bind"] for nm in self.names]

        base = np.array(m.params if params is None else params, float)
        base[self.switch] = 0.0
        self.ys, self.params = steady_state(m, base)
        # qz_criterium: occbin.solver keeps options_.qz_criterium when it is set (estimation sets 1 - 1e-6 for a
        # stationary initialisation, select_qz_criterium_value.m), else 1 + 1e-6
        self.ref = first_order(m, self.ys, self.params, qz_criterium=qz_criterium,
                               loglinear=False)   # piecewise rules are in levels
        self.P, self.Q = self.ref.G, self.ref.H
        self.n, self.n_exo = m.n_endo, m.n_exo
        self._regimes: dict[tuple, tuple] = {}
        mo = getattr(m, "matlab_options", None) or {}      # options_.occbin.simul.max_rule_size = ...; of the .mod file
        for part in ("occbin", "simul", "max_rule_size"):
            mo = mo.get(part) if hasattr(mo, "get") else None
        if mo is not None:
            self.max_rule_size = check_rule_size(mo, "options_.occbin.simul.max_rule_size")
        self._compile_constraints()

    @property
    def scale(self):
        """:attr:`pydyn.perturbation.FirstOrderSolution.scale` of the ordinary rule."""
        return self.ref.scale

    # ---------------------------------------------------------------- regime matrices
    def regime_matrices(self, regime: tuple):
        """(C, B, A, J, D): coefficients on y(-1), y, y(+1), u and the constant, for a regime."""
        if regime not in self._regimes:
            p = self.params.copy()
            for s, on in zip(self.switch, regime):
                p[s] = 1.0 if on else 0.0
            yy, x0, n = np.tile(self.ys, 3), self.model.exo_steady(), self.n

            def at(x):
                return (self.model.dynamic_jac(yy, x, p, self.ys),
                        self.model.dynamic_resid(yy, x, p, self.ys) if any(regime) else np.zeros(n))
            J, D = at(x0)
            if np.any(x0):                       # get_deriv.m evaluates the model at x = 0
                J0, D0 = at(np.zeros_like(x0))
                if not (np.allclose(J, J0, rtol=1e-12, atol=1e-14) and np.allclose(D, D0, rtol=1e-12, atol=1e-12)) \
                        and dynare_bug("occbin-zero-exogenous", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
                    J, D = J0, D0
            self._regimes[regime] = (J[:, :n], J[:, n:2 * n], J[:, 2 * n:3 * n], J[:, 3 * n:], D)
        return self._regimes[regime]

    # ---------------------------------------------------------------- constraints
    def _compile_constraints(self):
        """Compile the bind / relax conditions and their errors.  Everything here depends on the text of the
        ``occbin_constraints`` block only (the closures take the parameters and the steady state as arguments), so
        the closures are built once per model and shared by all Occbin instances (an estimation builds one
        instance per parameter vector)."""
        m = self.model
        key = tuple((c["bind"], c.get("relax") or None, c.get("error_bind") or None, c.get("error_relax") or None)
                    for c in m.occbin_constraints)
        cache = m.__dict__.setdefault("_occbin_cons_cache", {})
        if key not in cache:
            cache[key] = self._build_constraints()
        self._cons = cache[key]

    def _build_constraints(self):
        m = self.model

        def resolve(name, shift):
            if name in m._ie:
                if shift != 0:
                    raise NotImplementedError("leads/lags in occbin constraints")
                return f"z[:, {m._ie[name]}]"
            if name in m._ip:
                return f"params[{m._ip[name]}]"
            return None

        tr = Translator(resolve, steady=lambda v: f"ss[{m._ie[v]}]", shiftable=set(m._ie))
        ns = dict(NAMESPACE)
        ops = {"<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge}

        def fn(src):
            return eval("lambda z, params, ss: " + tr(src), ns)  # noqa: S307 - model expression

        def pair(expr):
            """(indicator, abs(lhs - rhs)) of a condition from one evaluation of its two sides; Dynare's default
            constraint error is abs(lhs - rhs)."""
            parts = _split_comparison(expr)
            if parts is None:
                f = fn(expr)

                def ev(z, params, ss):
                    v = np.asarray(f(z, params, ss), float)
                    return v != 0, v
                return ev
            lhs, op, rhs = fn(parts[0]), ops[parts[1]], fn(parts[2])

            def ev(z, params, ss):
                a, b = lhs(z, params, ss), rhs(z, params, ss)
                return np.asarray(op(a, b), float) != 0, np.abs(a - b)
            return ev

        def value(src):
            f = fn(src)
            return lambda z, params, ss: np.asarray(f(z, params, ss), float)

        cons = []
        for c in m.occbin_constraints:
            bind, relax = c["bind"], c.get("relax") or None
            eb_src, er_src = c.get("error_bind") or None, c.get("error_relax") or None
            # the defaults of ComputingTasks.cc (OccbinConstraintsStatement::writeOutput)
            pb = pair(bind)
            pr = pair(relax) if relax else None
            fb = value(eb_src) if eb_src else None
            fr = value(er_src) if er_src else None

            def ev(z, params, ss, pb=pb, pr=pr, fb=fb, fr=fr):
                ind_b, e_b = pb(z, params, ss)
                if fb is not None:
                    e_b = fb(z, params, ss)
                ind_r, e_r = (None, None) if pr is None else pr(z, params, ss)
                if fr is not None:
                    e_r = fr(z, params, ss)
                elif pr is None:
                    e_r = pb(z, params, ss)[1] if fb is not None else e_b      # abs(bind sides), not the error_bind
                return ind_b, e_b, ind_r, e_r

            def distances(z, params, ss, pb=pb, pr=pr):
                b = pb(z, params, ss)[1]
                return b, b if pr is None else pr(z, params, ss)[1], pr is None
            ev.distances = distances
            cons.append(ev)
        return tuple(cons)

    def _keep_ties(self, z_levels, bi, binding, relax):
        """Where the two sides of a condition are equal (``TIE_BOUND``) rounding would decide: the guess ``bi`` decides instead."""
        for j, ev in enumerate(self._cons):
            b, r, opposite = ev.distances(z_levels, self.params, self.ys)
            tie_b, tie_r, guess = np.abs(b) <= TIE_BOUND, np.abs(r) <= TIE_BOUND, bi[:, j]
            if opposite:
                binding[:, j] = np.where(tie_b, guess, binding[:, j])
                relax[:, j] = ~binding[:, j]
            else:
                binding[:, j] &= ~(tie_b & ~guess)
                relax[:, j] &= ~(tie_r & guess)
        return binding, relax

    def check(self, z_levels):
        """Return boolean arrays (binding, relax) and error arrays, each of shape (T, k).

        The errors are Dynare's ``err.binding_constraint_j`` / ``err.relax_constraint_j``: the
        ``error_bind`` / ``error_relax`` expressions of the ``occbin_constraints`` block if given,
        otherwise the absolute difference between the two sides of the bind / relax condition."""
        T, k = z_levels.shape[0], self.k
        binding, relax = np.empty((T, k), bool), np.empty((T, k), bool)
        eb, er = np.empty((T, k)), np.empty((T, k))
        params, ys = self.params, self.ys
        for j, ev in enumerate(self._cons):
            ib, e_b, ir, e_r = ev(z_levels, params, ys)
            binding[:, j] = ib
            eb[:, j] = e_b
            relax[:, j] = ~binding[:, j] if ir is None else ir
            er[:, j] = e_r
        return binding, relax, eb, er

    # ---------------------------------------------------------------- path for a given guess
    @staticmethod
    def last_regime_start(col) -> int:
        """1-based start of the last regime of a 0/1 column (``regime_start(end)`` in map_regime)."""
        ch = np.nonzero(col[1:] != col[:-1])[0]
        return int(ch[-1]) + 2 if len(ch) else 1

    def tmax(self, indicator) -> int:
        """Dynare's ``Tmax = max(regime_start(end)) - 1``: last period of the last binding regime, i.e. the last
        row at which any column changes, plus one (0 when nothing changes)."""
        rows = np.flatnonzero((indicator[1:] != indicator[:-1]).any(axis=1))
        return int(rows[-1]) + 1 if len(rows) else 0

    # Limit (bytes) of the memoised rules of one Occbin object: the store below and that of the compiled solver (occbin_kernel.Core)
    # together.  Both are only stores: a full one is emptied and fills again, and a rule computed again has the same bits.  Ordinary runs
    # need a few MB; extreme parameter vectors make tens of thousands of rules in one likelihood.  None: 128 MB, in Octave
    # mode 384 MB (there every period of a path needs the full matrices).  0 switches the memo off (and the compiled solver with it).
    rule_memo_bytes = None

    @property
    def itself(self):
        """The object, also from a weak proxy."""
        return self

    @property
    def memo_limit(self) -> int:
        """``rule_memo_bytes``, or its default for the present mode."""
        if self.rule_memo_bytes is None:
            from . import reflapack
            return (128 if reflapack.regroup() else 384) * 2 ** 20
        return int(self.rule_memo_bytes)

    #: see :meth:`rule_limit`; Inf: no limit (Dynare)
    max_rule_size = MAX_RULE_SIZE
    #: the last regime guess whose rules exploded: dict(periods, size, variable), else None
    last_explosion = None

    def set_max_rule_size(self, value):
        """``max_rule_size`` for the calls that follow."""
        value = check_rule_size(value)
        if value != self.max_rule_size:
            self.max_rule_size = value
            self.__dict__.pop("_occ_cores", None)
            if "_rule_trie" in self.__dict__:
                self._empty_rules()

    @property
    def rule_limit(self):
        """The largest entry that the row of each variable may have in the rules (T, R, C) of a regime guess (an array), or None: no limit
        (``max_rule_size = Inf``, or ``replicate_dynare_bugs``).  It is ``max_rule_size`` times the largest entry of the variable's ordinary rule, where that
        is above 1: the units of a variable do not matter."""
        if np.isinf(self.max_rule_size) or getattr(self.model, "_replicate_dynare_bugs", False):
            return None
        if "_ordinary" not in self.__dict__:
            self._ordinary = np.maximum(np.abs(self.P).max(axis=1), np.abs(self.Q).max(axis=1, initial=0.0))
        return self.max_rule_size * np.maximum(1.0, self._ordinary)

    def solve_rule(self, mats, following, periods):
        """[T, R, C] of a period in the regime ``mats`` when the rule of the next one is ``following``; ``periods``: how many periods of the
        guess are left.  :class:`OccbinExplosionError` above ``rule_limit``.  (A step of the recursion multiplies the entries by a
        moderate number; from ordinary entries straight to huge ones is a singular system, for which ``_regime_solve`` has a solution.)"""
        C, B, A, J, D = mats
        T_next, _, C_next = following
        M, rhs, limit = -(B + A @ T_next), np.column_stack([C, J, A @ C_next + D]), self.rule_limit
        if limit is None:
            return _regime_solve(M, rhs)
        if (np.maximum(np.abs(T_next).max(axis=1), np.abs(C_next)) > 1e-4 * limit).any():
            try:
                self._check_size(np.linalg.solve(M, rhs), limit, periods)
            except np.linalg.LinAlgError:
                pass
        sol = _regime_solve(M, rhs)
        self._check_size(sol, limit, periods)
        return sol

    def _check_size(self, sol, limit, periods):
        size = np.abs(sol).max(axis=1)
        if (size > limit).any():                       # (NaN: no)
            i = int(np.nanargmax(size / limit))
            self.last_explosion = dict(periods=int(periods), size=float(size[i]), variable=self.model.endo_names[i], limit=float(limit[i]))
            self.rule_too_large()

    def rule_too_large(self):
        raise OccbinExplosionError(self.explosion_text())

    def explosion_text(self) -> str:
        e = self.last_explosion
        if e is None:
            return "the decision rules of a regime guess explode (error 314)"
        return (f"the decision rules of a regime guess explode (error 314): with the constraint in force for {e['periods']} periods the rule of "
                f"{e['variable']} has an entry of {e['size']:.1e}, above the limit of {e['limit']:.1e}. The constraint does not let go at these parameters, or "
                "the model has no stable path back. The limit is the option max_rule_size (Inf: none, as in Dynare)")

    def _empty_rules(self):
        self._rule_trie = {}                          # (parent node, regime code) -> node
        self._rule_node = [(self.P, None, np.zeros(self.n))]       # node -> rule; node 0 is the reference rule
        self._rule_bytes = 0                          # bytes held by the memoised rules (nodes beyond node 0)

    def rules(self, indicator: np.ndarray, Tmax: int | None = None):
        """Time-varying rules y_t = T_t y_{t-1} + R_t u_t + C_t for t = 1..Tmax (list of tuples).

        The rule of period i depends on the regimes of periods i..Tmax only, so rules are memoised in a trie keyed
        from the end of the guess (node: parent node and regime code of the period).  Every rule is computed once
        per Occbin instance, by the recursion step below, and the memoised values are the ones a fresh recursion
        produces bit for bit.  The arrays are shared between calls: do not modify them."""
        if Tmax is None:
            Tmax = self.tmax(indicator)
        if Tmax == 0:
            return []
        k = self.k
        if "_rule_trie" not in self.__dict__:
            self._rule_weights = 1 << np.arange(k)
            self._empty_rules()
        trie, nodes = self._rule_trie, self._rule_node
        codes = (indicator[:Tmax] @ self._rule_weights).tolist()
        # Dynare takes the regime of the last binding period from the guess for two constraints (10, 11, else 01)
        # and as "binding" for one constraint
        codes[-1] = 1 if k == 1 else (codes[-1] or 2)
        out = [None] * Tmax
        node, room = 0, None
        for i in range(Tmax - 1, -1, -1):
            child = trie.get((node, codes[i])) if node is not None else None
            if child is None:
                reg = tuple(bool(codes[i] >> j & 1) for j in range(k))
                n = self.n
                try:
                    sol = self.solve_rule(self.regime_matrices(reg), nodes[node] if node is not None else rule, Tmax - i)
                except OccbinExplosionError:            # (simulate() gives the error its period)
                    if node is not None:
                        trie[(node, codes[i])] = -1
                    raise
                rule = (np.ascontiguousarray(sol[:, :n]), np.ascontiguousarray(sol[:, n:n + self.n_exo]), sol[:, -1].copy())
                size = sum(a.nbytes for a in rule)
                if room is None:                       # what the compiled solvers leave
                    room = self.memo_limit
                    room -= sum(c.leave(room) for c in self.__dict__.get("_occ_cores", {}).values() if c is not None)
                if node is not None and self._rule_bytes + size <= room:
                    nodes.append(rule)
                    self._rule_bytes += size
                    child = trie[(node, codes[i])] = len(nodes) - 1
                else:                                  # the store is full: empty it for the calls to come, store nothing more in this one
                    if node is not None:
                        self._empty_rules()
                    node, out[i] = None, rule
                    continue
            if child < 0:                              # known to be too large
                self.rule_too_large()
            node = child
            out[i] = nodes[node]
        return out

    def path(self, indicator: np.ndarray, init: np.ndarray, shock: np.ndarray, Tmax: int | None = None):
        """Deviations from steady state for len(indicator) periods given a regime guess."""
        rules = self.rules(indicator, Tmax)
        N, nr = indicator.shape[0], len(rules)
        z = np.empty((N, self.n))
        if N == 0:
            return z, rules
        P, dot = self.P, np.dot
        if nr:
            T, R, C = rules[0]
            row = dot(T, init)
            row += C
            row += dot(R, shock)
        else:
            row = dot(P, init)
            row += dot(self.Q, shock)
        z[0] = row
        for t in range(1, min(nr, N)):
            T, _R, C = rules[t]
            row = z[t]
            dot(T, z[t - 1], out=row)
            row += C
        for t in range(max(nr, 1), N):               # beyond the last rule: the reference rule, allocation free
            dot(P, z[t - 1], out=z[t])
        return z, rules

    @staticmethod
    def map_regime(col):
        regime, start = [int(col[0])], [1]
        for i in range(1, len(col)):
            if int(col[i]) != regime[-1]:
                regime.append(int(col[i]))
                start.append(i + 1)
        return regime, start

    def _apply_regime_guess(self, bi, per):
        """Dynare's ``init_regime`` guess for one shock period: fill the columns of ``bi`` from
        [(regime, start), ...] (one pair per constraint, starts 1-based), as in solve_*_constraint.m.
        Like MATLAB's indexed assignment, a start beyond the current rows grows the matrix."""
        bi = bi.copy()
        for j, (regime, start) in enumerate(per):
            bi[:, j] = bool(regime[-1])
            for ir in range(len(regime) - 1):
                a, b = int(start[ir]) - 1, int(start[ir + 1]) - 1
                if b > bi.shape[0]:
                    bi = np.vstack([bi, np.zeros((b - bi.shape[0], self.k), bool)])
                bi[a:b, j] = bool(regime[ir])
        return bi

    @staticmethod
    def _set_milp_limit(solver, limit):
        """``obc_milp_time_limit`` on a (cached) solver: the integer programmes outside cubature.  ``None`` restores the default:
        ``obc.REGIME_MILP_TIME_LIMIT`` for the regime formulation, no limit for the LCP's complete search."""
        from .obc import REGIME_MILP_TIME_LIMIT, RegimeOBC
        rb = getattr(solver, "rb", None)                         # HigherOrderRegime
        nb = getattr(solver, "news", None)                       # HigherOrderNews (LCP)
        target = rb if rb is not None else nb if nb is not None else solver
        if isinstance(target, RegimeOBC):
            target.milp_time_limit = REGIME_MILP_TIME_LIMIT if limit is None else limit
        else:
            target.milp_time_limit = None if limit is None or np.isinf(limit) else limit

    def _higher_order_solver(self, o, check_ahead_periods=200, max_check_ahead_periods=np.inf):
        """The cached ``HigherOrderNews`` / ``HigherOrderRegime`` for the ``obc_*`` options ``o`` (keywords of ``simulate``)."""
        from .obc_ho import HigherOrderNews, RUN_START
        order, cubature = _op.parse_order(o["obc_order"]), _op.parse_flag(o["obc_cubature"], "obc_cubature")
        horizon = _op.parse_int(o["obc_horizon"], "obc_horizon")
        check_ahead = o["obc_check_ahead"]
        ca = _op.parse_int(check_ahead, "obc_check_ahead", 0) if check_ahead is not None else \
            (int(check_ahead_periods) if check_ahead_periods != 200 else 40)
        ca = int(min(ca, max_check_ahead_periods if max_check_ahead_periods is not None else np.inf, 400))
        urun = o["obc_cubature_undecided_run_start"]
        opts = dict(
            periods_of_uncertainty=_op.parse_int(o["obc_periods_of_uncertainty"], "obc_periods_of_uncertainty"),
            qmc_level=_op.parse_int(o["obc_qmc_level"], "obc_qmc_level", 0),
            regions=_op.parse_regions(o["obc_cubature_regions"]), m_diagnostic=_op.parse_mdiag(o["obc_m_diagnostic"]),
            cubature_milp_time_limit=_op.parse_nothing_or(lambda a: _op.parse_float(a, "obc_cubature_milp_time_limit"),
                                                          o["obc_cubature_milp_time_limit"], "obc_cubature_milp_time_limit"),
            cubature_failure_tolerance=_op.parse_float(o["obc_cubature_failure_tolerance"], "obc_cubature_failure_tolerance",
                                                       0.0, 1.0, open_hi=True),
            cubature_undecided_tolerance=_op.parse_float(o["obc_cubature_undecided_tolerance"],
                                                         "obc_cubature_undecided_tolerance", 0.0, 1.0, open_hi=True),
            cubature_undecided_min_points=_op.parse_int(o["obc_cubature_undecided_min_points"],
                                                        "obc_cubature_undecided_min_points", 0),
            cubature_undecided_period_tolerance=_op.parse_nothing_or(
                lambda a: _op.parse_float(a, "obc_cubature_undecided_period_tolerance", 0.0, 1.0, open_hi=True),
                o["obc_cubature_undecided_period_tolerance"], "obc_cubature_undecided_period_tolerance"),
            cubature_undecided_run_start=RUN_START if urun is None else
            _op.parse_int(urun, "obc_cubature_undecided_run_start", 0))
        if opts["cubature_failure_tolerance"] > 0 and not cubature:
            raise ValueError("obc_cubature_failure_tolerance > 0 needs obc_cubature=True")
        formulation = o["obc_formulation"]
        linearisation, pruning = o.get("obc_linearisation", "steady_state"), o.get("obc_pruning", "dynare")
        if linearisation != "steady_state" and order < 2:
            raise ValueError(f"obc_linearisation='{linearisation}' needs obc_order=2 or 3 (the order of the solution the point of "
                             "approximation is computed from; the simulation itself is first order around it)")
        if pruning != "dynare" and (order < 2 or linearisation != "steady_state"):
            raise ValueError("obc_pruning='lan_meyer_gohde' needs a pruned simulation of order 2 or 3 (obc_order), and no obc_linearisation")
        key = (horizon, ca, order, cubature, formulation, linearisation, pruning, tuple(sorted((k, str(v)) for k, v in opts.items())))
        cache = self.__dict__.setdefault("_news_ho", {})
        if key not in cache:
            cache[key] = HigherOrderNews(self.model, order=order, horizon=horizon, check_ahead=ca, params=self.params,
                                         cubature=cubature, obc_formulation=formulation, linearisation=linearisation,
                                         pruning=pruning, **opts)
        return cache[key]

    # ---------------------------------------------------------------- order 2 / cubature (obc_method='news')
    def _simulate_ho(self, shocks, periods, check_ahead_periods, max_check_ahead_periods, init, exo_pos, obc_horizon, obc_selection,
                     obc_formulation, obc_order, obc_cubature, pou, qmc_level, regions, check_ahead, mdiag, milp, ftol, utol, umin,
                     uptol, urun, milp_limit=None, linearisation="steady_state", pruning="dynare") -> OccbinResult:
        """``Occbin.simulate(obc_method='news', obc_order=2 / obc_cubature=True)``: ``HigherOrderNews`` (see ``simulate``)."""
        order, cubature = _op.parse_order(obc_order), _op.parse_flag(obc_cubature, "obc_cubature")
        if obc_formulation == "hybrid":
            raise ValueError("obc_formulation='hybrid' is not available with obc_order=2 or obc_cubature: use 'auto', 'lcp' or 'regime'")
        if obc_selection != "occbin":
            raise ValueError(f"obc_selection={obc_selection!r} is not implemented with obc_order=2 or obc_cubature (only 'occbin')")
        h = self._higher_order_solver(dict(
            obc_horizon=obc_horizon, obc_formulation=obc_formulation, obc_order=order, obc_cubature=cubature,
            obc_periods_of_uncertainty=pou, obc_qmc_level=qmc_level, obc_cubature_regions=regions, obc_check_ahead=check_ahead,
            obc_m_diagnostic=mdiag, obc_cubature_milp_time_limit=milp, obc_cubature_failure_tolerance=ftol,
            obc_cubature_undecided_tolerance=utol, obc_cubature_undecided_min_points=umin,
            obc_cubature_undecided_period_tolerance=uptol, obc_cubature_undecided_run_start=urun,
            obc_linearisation=linearisation, obc_pruning=pruning), check_ahead_periods,
            max_check_ahead_periods)
        self._set_milp_limit(h, milp_limit)
        horizon, ca = h.T, h.N - h.T
        n, n_exo, m = self.n, self.n_exo, self.model
        shocks_in = np.atleast_2d(np.asarray(shocks, float))
        exo_idx = tuple(range(n_exo)) if exo_pos is None else \
            tuple(m._ix[p] if isinstance(p, str) else int(p) for p in np.atleast_1d(np.asarray(exo_pos, dtype=object)))
        if shocks_in.shape[1] != len(exo_idx):
            raise ValueError(f"shocks have {shocks_in.shape[1]} columns but exo_pos selects {len(exo_idx)} shocks")
        S = shocks_in.shape[0]
        n_periods = max(int(periods), S)
        sh = np.zeros((n_periods, n_exo))                    # every period is solved: periods after the shocks are zero realisations
        sh[:S, list(exo_idx)] = shocks_in
        h.stats.update({k: 0 for k in h.stats})
        y0 = None if init is None or np.size(init) == 0 else np.asarray(init, float).ravel() + self.ys   # init: deviations; h wants levels
        # (from the deterministic steady state; without init the run starts at the point of approximation, as DynareOBC does)
        r = h.simulate(sh, init=y0)
        T = h.T
        nw = len(h.rb.cols) if hasattr(h, "rb") else h.n_c
        block_con = [jj for jj, _ in h.rb.cols] if hasattr(h, "rb") else list(range(h.n_c))
        history = []
        some = (r["wedges"] != 0).any(axis=1).tolist()
        for t in range(n_periods):
            if not some[t]:
                history.append([([0], [1]) for _ in range(self.k)])
                continue
            w = r["wedges"][t]
            tol = 1e-9 * max(1.0, float(np.abs(w).max())) if w.any() else 0.0
            flags = np.zeros((self.k, T), np.int64)
            for b in range(nw):
                flags[block_con[b]] |= (w[b * T:(b + 1) * T] > tol).astype(np.int64)
            history.append([self.map_regime(flags[c]) if flags[c].any() else ([0], [1]) for c in range(self.k)])
        linear = r["without_bound"]
        self._news_solver = h
        res = OccbinResult(piecewise=r["with_bound"], linear=linear, shocks=shocks_in, regime_history=history, ys=self.ys, exo_pos=exo_idx)
        res.news = dict(method="news", order=order, pruning=pruning, linearisation=linearisation, approximation_point=h.ob.ys.copy(), cubature=cubature, formulation=getattr(h, "formulation", "lcp"), solver="ho",
                        horizon=T, selection="occbin", wedges=r["wedges"], relevant=r["relevant"], dropped=r["dropped"],
                        dropped_a=r["dropped_a"], dropped_b=r["dropped_b"], dropped_c=r["dropped_c"], run_relevant=r["run_relevant"],
                        run_dropped_bc=r["run_dropped_bc"], run_share=r["run_share"], cubature_points=h.stats.get("cubature_points", 0),
                        relevant_points=h.stats.get("relevant_points", 0), check_ahead=ca, regions=h.regions)
        return res

    # ---------------------------------------------------------------- simulation
    @with_moments
    def simulate(self, shocks, periods=100, check_ahead_periods=200, maxit=30, init=None,
                 curb_retrench=False, *, periodic_solution=False, periodic_solution_threshold=1,
                 periodic_solution_strict=True, init_regime=None, init_binding_indicator=None,
                 max_check_ahead_periods=np.inf, max_rule_size=None, reset_check_ahead_periods_in_new_period=False,
                 reset_regime_in_new_period=False, exo_pos=None, algo_truncation=1,
                 obc_method="occbin", obc_horizon=40, obc_selection="occbin", obc_formulation="auto",
                 obc_order=1, obc_cubature=False, obc_periods_of_uncertainty=16, obc_qmc_level=11, obc_cubature_regions="all",
                 obc_check_ahead=None, obc_m_diagnostic="s", obc_cubature_milp_time_limit=None, obc_cubature_failure_tolerance=0.0,
                 obc_cubature_undecided_tolerance=0.005, obc_cubature_undecided_min_points=3,
                 obc_cubature_undecided_period_tolerance=None, obc_cubature_undecided_run_start=None,
                 obc_milp_time_limit=None, obc_linearisation="steady_state", obc_pruning="dynare",
                 _keep_at_tie=False, _whole_guess=None) -> OccbinResult:
        """Piecewise-linear simulation under a sequence of unanticipated shocks (Dynare's
        ``occbin.solver`` with the ``simul`` options, defaults as in ``set_default_options.m``).

        ``shocks`` has shape (n_shock_periods, n_exo), or (n_shock_periods, len(exo_pos)) when
        ``exo_pos`` (0-based positions or names of the exogenous variables, Dynare's ``exo_pos``)
        is given. The simulation runs for ``periods`` periods. ``init`` is ``endo_init``:
        deviations from steady state in declaration order.

        ``init_regime`` (Dynare's ``init_regime``) is a list with one entry per leading shock period,
        each a list of ``(regime, regime_start)`` pairs, one per constraint, i.e. the format of
        ``OccbinResult.regime_history``. ``init_binding_indicator`` is a (rows, n_constraints)
        0/1 array: the initial guess for the first shock period.

        Failures raise OccbinError whose ``error_flag`` is Dynare's (310-313); see OccbinError.

        ``max_rule_size`` (pydyn's; default 1e10, or ``options_.occbin.simul.max_rule_size`` of the .mod file): the search ends with
        :class:`OccbinExplosionError` (314) at a regime guess whose decision rules have a larger entry (:attr:`rule_limit`);
        ``np.inf``: no limit, as in Dynare.

        ``obc_method`` selects the solution method: ``'occbin'`` (default, everything above) or ``'news'`` (``'minnorm'``, JDyn's name, is ``'news'`` with ``obc_selection='min_wedge'``)
        (news shocks: a linear complementarity problem, ``pydyn.obc.NewsOBC``, when every constraint is one
        complementary pair, otherwise the general regime formulation ``pydyn.obc.RegimeOBC``; ``obc_horizon``
        is the number of periods in which wedges may be non-zero and ``check_ahead_periods`` the further
        periods checked, capped at 400).  ``obc_selection`` (with ``'news'`` only): which solution to return when a
        state has several (a one-constraint model): ``'occbin'`` (default: the one the guess-and-verify / active-set
        iteration reaches), ``'shortest'``, ``'longest'`` (fewest, most binding periods among the single-spell
        solutions) or ``'min_wedge'`` (smallest sum of squared wedges); see ``NewsOBC.simulate``.  The OccBin-specific options (regime guesses, periodic solutions, ``maxit``,
        ``curb_retrench``) do not apply to ``'news'`` and are refused if set.

        ``obc_formulation`` (with ``'news'`` only): ``'auto'`` (default: the LCP when every constraint is one exactly complementary pair,
        otherwise, including pairs that are only approximately complementary, the regime formulation), ``'lcp'`` (refused unless every constraint is one complementary pair), ``'regime'``
        (``RegimeOBC``: regime sequences accepted by OccBin's own test in levels; any model), ``'hybrid'`` (the LCP, kept only if its regime
        sequence passes OccBin's test in levels over the whole anticipated path, else ``RegimeOBC`` for that period; one-pair models only).
        It matters for constraints flagged ``approx`` (the condition and the linearised equation differ by a small term): there the LCP
        and OccBin can pick different regimes at a knife-edge period (docs/OBC_ESTIMATION.md, 'Approx-class constraints').

        Higher order (``obc_method='news'`` only): ``obc_order=2`` or 3 and / or ``obc_cubature=True`` simulate with
        ``pydyn.obc_ho.HigherOrderNews`` (``HigherOrderRegime`` for the regime formulation; ``obc_formulation='hybrid'`` is refused), DynareOBC's
        loop: every one of the ``periods`` periods is solved (a period after the last shock is a zero realisation, not a continuation),
        ``piecewise`` is the simulation with the bound, ``linear`` the pruned simulation without it, ``regime_history`` marks the periods with
        positive wedges, and ``res.news`` carries ``wedges`` and per period ``relevant``, ``dropped``, ``dropped_a/b/c`` (cubature points), the running
        totals and ``cubature_points`` / ``relevant_points`` of the run.  ``obc_periods_of_uncertainty``, ``obc_qmc_level``, ``obc_cubature_regions``
        (``'all'`` or k), ``obc_cubature_milp_time_limit``, ``obc_cubature_failure_tolerance`` and the ``obc_cubature_undecided_*`` options are those of
        ``HigherOrderNews`` (docs/OBC_CUBATURE_FAILURES.md) and have an effect with ``obc_cubature=True`` only; ``obc_m_diagnostic`` (``'s'``, ``'full'``,
        ``False``) is the LCP's M-matrix test.  ``obc_check_ahead`` is the number of periods checked beyond the horizon (default: an explicit
        ``check_ahead_periods``, else 40).  The same options are the native mod-file lines ``options_.occbin.obc_order = 2;`` etc. (``mod_options``).
        ``obc_linearisation``: ``'steady_state'`` (default), ``'rss'`` or ``'mean'`` (DynareOBC's ``FirstOrderAroundRSS`` /
        ``FirstOrderAroundMean``; ``pydyn.obc_rss``): the risky steady state or ergodic mean is computed from the order-``obc_order``
        solution (2 or more, required) and the method then runs at first order around it (M, constant, simulation, cubature). The
        run starts at that point; ``res.ys`` stays the deterministic steady state and ``res.news['approximation_point']`` is the point.
        An error if the point violates the bound.

        ``obc_order=3``: the pruned third-order simulation of ``stoch_simul(order=3, pruning)`` (``pydyn.obc_ho3``); the model must have been
        preprocessed with third derivatives.  ``obc_pruning``: ``'dynare'`` (default) or ``'lan_meyer_gohde'`` (DynareOBC): the recursions are
        identical at orders 2 and 3; only the start differs (``stoch_simul``: every component at zero; DynareOBC: at its ergodic mean).

        Refused: a higher-order option with ``obc_method='occbin'``, ``obc_selection`` other than ``'occbin'``, OccBin's regime options
        (as for order 1), ``obc_cubature_failure_tolerance > 0`` without cubature, and invalid values.
        """
        obc_method, obc_selection = canonical_obc(obc_method, obc_selection)
        obc_linearisation = _op.parse_linearisation(obc_linearisation)
        obc_pruning = _op.parse_pruning(obc_pruning)
        if obc_method == "occbin" and obc_pruning != "dynare":
            raise ValueError("obc_pruning needs obc_method='news'")
        if obc_method == "occbin" and obc_linearisation != "steady_state":
            raise ValueError("obc_linearisation needs obc_method='news'")
        if obc_selection not in OBC_SELECTIONS:
            raise ValueError(f"unknown obc_selection {obc_selection!r}: use one of {', '.join(map(repr, OBC_SELECTIONS))}")
        if obc_method == "occbin" and (_op.parse_order(obc_order) != 1 or _op.parse_flag(obc_cubature, "obc_cubature")):
            raise ValueError("obc_order=2 / 3 and obc_cubature need obc_method='news'")
        if obc_method == "occbin" and obc_selection != "occbin":
            raise ValueError(f"obc_selection={obc_selection!r} needs obc_method='news': OccBin's own solver returns "
                             "the solution that its guess-and-verify iteration reaches")
        milp_limit = _op.parse_time_limit(obc_milp_time_limit)
        if obc_method == "occbin" and milp_limit is not None:
            raise ValueError("obc_milp_time_limit needs obc_method='news'")
        if obc_method != "occbin":
            if obc_method != "news":
                raise ValueError(f"unknown obc_method {obc_method!r}: use 'occbin' or 'news'")
            if (init_regime is not None or init_binding_indicator is not None or periodic_solution
                    or curb_retrench or reset_regime_in_new_period):
                raise ValueError("init_regime, init_binding_indicator, periodic_solution, curb_retrench and "
                                 "reset_regime_in_new_period are OccBin options and do not apply to obc_method='news'")
            from .obc import NewsOBC, RegimeOBC, constraint_objects
            from .obc import HybridOBC
            if obc_formulation not in ("auto", "lcp", "regime", "hybrid"):
                raise ValueError(f"unknown obc_formulation {obc_formulation!r}: use 'auto', 'lcp', 'regime' or 'hybrid'")
            _op.parse_regions(obc_cubature_regions)                      # validated whether or not cubature is on
            if (_op.parse_float(obc_cubature_failure_tolerance, "obc_cubature_failure_tolerance", 0.0, 1.0, open_hi=True) > 0
                    and not _op.parse_flag(obc_cubature, "obc_cubature")):
                raise ValueError("obc_cubature_failure_tolerance > 0 needs obc_cubature=True")
            if (_op.parse_order(obc_order) != 1 or _op.parse_flag(obc_cubature, "obc_cubature")
                    or obc_linearisation != "steady_state" or obc_pruning != "dynare"):
                return self._simulate_ho(shocks, periods, check_ahead_periods, max_check_ahead_periods, init, exo_pos, obc_horizon,
                                         obc_selection, obc_formulation, obc_order, obc_cubature, obc_periods_of_uncertainty,
                                         obc_qmc_level, obc_cubature_regions, obc_check_ahead, obc_m_diagnostic,
                                         obc_cubature_milp_time_limit, obc_cubature_failure_tolerance,
                                         obc_cubature_undecided_tolerance, obc_cubature_undecided_min_points,
                                         obc_cubature_undecided_period_tolerance, obc_cubature_undecided_run_start,
                                         milp_limit, obc_linearisation, obc_pruning)
            key = (int(obc_horizon), int(min(check_ahead_periods, 400))) + (() if obc_formulation == "auto" else (obc_formulation,))
            cache = self.__dict__.setdefault("_news", {})
            if key not in cache:
                # one complementary pair per constraint: Holden's LCP; otherwise the general regime formulation
                cos = constraint_objects(self)
                lcp = all(c.cls == "complementarity" for c in cos)
                exact = lcp and all(c.approx == 0.0 for c in cos)      # 'auto': approximate pairs go to the regime formulation
                if obc_formulation in ("lcp", "hybrid") and not lcp:
                    raise ValueError(f"obc_formulation={obc_formulation!r} needs every constraint to be one complementary pair; use 'auto' or 'regime'")
                cls = {"auto": NewsOBC if exact else RegimeOBC, "lcp": NewsOBC, "regime": RegimeOBC, "hybrid": HybridOBC}[obc_formulation]
                cache[key] = solver = cls(self, horizon=key[0], check_ahead=key[1])
                for s in (solver, getattr(solver, "lcp_obc", None)):          # kept by this object: no cycle, the memory goes with it
                    if s is not None:
                        s.ob = weakref.proxy(self)
            self._set_milp_limit(cache[key], milp_limit)
            self._news_solver = cache[key]              # its diagnostics on M: oo_.occbin.news.diagnostics
            return cache[key].simulate(shocks, periods=periods, init=init, exo_pos=exo_pos, selection=obc_selection)
        if max_rule_size is not None:
            self.set_max_rule_size(max_rule_size)
        k, n, n_exo, m = self.k, self.n, self.n_exo, self.model
        shocks_in = np.atleast_2d(np.asarray(shocks, float))
        if exo_pos is None:
            exo_idx = tuple(range(n_exo))
        else:
            exo_idx = tuple(m._ix[p] if isinstance(p, str) else int(p) for p in np.atleast_1d(np.asarray(exo_pos, dtype=object)))
        if shocks_in.shape[1] != len(exo_idx):
            raise ValueError(f"shocks have {shocks_in.shape[1]} columns but exo_pos selects {len(exo_idx)} shocks")
        S = shocks_in.shape[0]
        shocks = np.zeros((S, n_exo))
        shocks[:, list(exo_idx)] = shocks_in
        n_periods = max(periods, S)
        max_check = np.inf if max_check_ahead_periods is None else max_check_ahead_periods
        if check_ahead_periods > max_check:          # occbin.solver: check_ahead cannot exceed max
            # solver.m lines 77-80 re-set it to the maximum but their message uses the undefined variable ``simul``: Dynare stops
            if dynare_bug("occbin-check-ahead-periods", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
                raise OccbinError("occbin::options::simul_check_ahead_periods cannot exceed simul_max_check_ahead_periods "
                                  "(Dynare 7.2 then stops: 'simul' undefined in occbin.solver)")
            check_ahead_periods = int(max_check)
        if init_binding_indicator is not None and np.size(init_binding_indicator):
            init_binding_indicator = np.asarray(init_binding_indicator, bool).reshape(-1, k)
            n0 = max(check_ahead_periods, n_periods - S)
            if n0 >= max_check:                      # Dynare cuts the guess at max_check_ahead_periods + 1 rows
                init_binding_indicator = init_binding_indicator[:max(int(max_check), 0) + 1]
            if init_binding_indicator.shape[0] > n0 + 1:
                exc = ValueError(f"init_binding_indicator has {init_binding_indicator.shape[0]} rows, more than the {n0 + 1} periods of "
                                  "the path that is checked (the larger of check_ahead_periods and the periods after the last shock, "
                                  "plus one): raise check_ahead_periods or give fewer rows. Dynare stops here with an index error")
                exc.matlab_message = str(exc)        # an error of Dynare's too: try/catch in a .mod file sees it
                raise exc
        if _whole_guess is None:                     # the guess of a regime that ends after the window (occbin-window-cuts-guess)
            _whole_guess = bool(init_regime) and maxit > 1 and not np.isfinite(max_check) and not reset_regime_in_new_period and \
                max(int(s[-1]) for per in init_regime[:S] for _, s in per) > max(check_ahead_periods, n_periods - S) + 1 and \
                not dynare_bug("occbin-window-cuts-guess", getattr(self.model, "_replicate_dynare_bugs", False), self.model)
        out = self._simulate_compiled(shocks, shocks_in, exo_idx, n_periods, init, init_regime, init_binding_indicator, dict(
            maxit=maxit, check_ahead=check_ahead_periods, max_check=max_check, curb=curb_retrench, periodic=periodic_solution,
            threshold=periodic_solution_threshold, strict=periodic_solution_strict, reset_ahead=reset_check_ahead_periods_in_new_period,
            reset_regime=reset_regime_in_new_period, truncation=algo_truncation, flags=int(_keep_at_tie) + 2 * int(_whole_guess)))
        if out is not None:
            return out
        n0 = max(check_ahead_periods, n_periods - S)  # nperiods_0
        y0 = np.zeros(n) if init is None or np.size(init) == 0 else np.asarray(init, float).ravel().copy()
        init_orig = y0.copy()

        bi = np.zeros((0, k), bool) if init_binding_indicator is None else \
            np.asarray(init_binding_indicator, bool).reshape(-1, k)
        if bi.shape[0] < n0 + 1:
            bi = np.vstack([bi, np.zeros((n0 + 1 - bi.shape[0], k), bool)])

        piecewise = np.zeros((n_periods, n))
        history, iters, periodic_flags, diag = [], [], [], []
        z = used = None
        ss_out, rules_cur = [], []

        def first_rule(rules):
            return rules[0] if rules else (self.P, self.Q, np.zeros(n))

        for sp in range(S):
            changed, it, increased = True, 0, False
            is_periodic = is_loop = False
            guess_it = init_regime is not None and sp < len(init_regime)
            hist = []
            max_err = np.full(maxit, np.nan)
            viol_exp = np.zeros(maxit, bool)
            n_viol = np.zeros(maxit)
            shock_here = sp == 0 or np.any(shocks[sp] != 0)
            chosen_periodic, selected = False, None

            while changed and it < maxit and not is_periodic and not is_loop:
                it += 1
                if bi[-1].any() and n0 < max_check:
                    bi = np.vstack([bi, np.zeros((1, k), bool)])
                    n0 += 1
                    increased = True
                elif n0 >= max_check:
                    bi = bi[:int(max_check) + 1].copy()
                    bi[-1] = False
                if bi.shape[0] < n0 + 1:
                    bi = np.vstack([bi, np.zeros((n0 + 1 - bi.shape[0], k), bool)])
                if it == 1 and guess_it:
                    if _whole_guess and not np.isfinite(max_check):
                        end = max(int(s[-1]) for _, s in init_regime[sp])
                        bi = np.vstack([bi, np.zeros((max(end - bi.shape[0], 0), k), bool)])
                    bi = self._apply_regime_guess(bi, init_regime[sp])
                    n0 = bi.shape[0] - 1
                used = bi.copy()
                hist.append(used)

                if shock_here:
                    if it == 1 and reset_regime_in_new_period:
                        if reset_check_ahead_periods_in_new_period:
                            n0 = max(check_ahead_periods, n_periods - S)
                            bi = np.zeros((n0 + 1, k), bool)
                        else:
                            bi = np.zeros_like(bi)
                        used = bi.copy()
                        hist[-1] = used
                    z, rules_cur = self._path_of(sp + 1, used, y0, shocks[sp], self.tmax(used))
                    cur_trc = first_rule(rules_cur)
                    binding, relax, eb, er = self.check(z + self.ys)
                    if _keep_at_tie:
                        binding, relax = self._keep_ties(z + self.ys, bi, binding, relax)
                    L = bi.shape[0]
                    if np.isfinite(max_check) and max_check < L:
                        E, pad = int(max_check), L - int(max_check)
                    else:
                        E, pad = L, 0
                    new_viol = binding[:E] & ~bi[:E]
                    new_rel = relax[:E] & bi[:E]
                    if new_viol.any() or new_rel.any():
                        max_err[it - 1] = np.max(np.abs(np.concatenate([eb[:E][new_viol], er[:E][new_rel]])))
                        changed = True
                        viol_exp[it - 1] = new_viol.any()
                    else:
                        changed = False
                        max_err[it - 1] = 0.0
                    # enforce the unconstrained regime beyond max_check_ahead_periods
                    bind_new = np.vstack([binding[:E], np.zeros((pad, k), bool)])
                    rel_new = np.vstack([relax[:E], np.ones((pad, k), bool)])
                    if k == 1:   # solve_one_constraint: sum(bi - next guess), can be negative
                        n_viol[it - 1] = np.sum(bi.astype(int) - ((bi | bind_new) & ~(bi & rel_new)).astype(int))
                    else:        # solve_two_constraints: (bi - (bi|new)) & ~(bi&relax), i.e. newly binding periods
                        n_viol[it - 1] = max(int(np.sum(~bi[:, c] & bind_new[:, c])) for c in range(k))
                    if curb_retrench:
                        # slow the update down: release at most the last binding period per constraint
                        retrench = np.zeros_like(bi)
                        for j in range(k):
                            rb = np.nonzero(relax[:E, j] & bi[:E, j])[0]
                            r_all, b_all = np.nonzero(relax[:E, j])[0], np.nonzero(bi[:E, j])[0]
                            # Dynare releases it only if the relax condition also holds at or after the last period in which the
                            # constraint is assumed to bind, which rounding can decide
                            if len(rb) and (r_all[-1] >= b_all[-1] or not dynare_bug(
                                    "occbin-curb-retrench-rounding", getattr(self.model, "_replicate_dynare_bugs", False), self.model)):
                                retrench[rb[-1], j] = True
                        bi = (bi | bind_new) & ~retrench
                    else:
                        bi = (bi | bind_new) & ~(bi & rel_new)

                    if it > 1 and changed and not increased:
                        is_loop = any(h.shape == bi.shape and np.array_equal(h, bi) for h in hist[:it - 1])
                        prev = hist[it - 2]
                        same = prev.shape == bi.shape and np.array_equal(prev, bi)
                        if k == 1:
                            small = int(np.sum(used.astype(int) - bi.astype(int))) <= periodic_solution_threshold
                        else:
                            small = all(int(np.sum(used[:, c].astype(int) - bi[:, c].astype(int))) <= periodic_solution_threshold
                                        for c in range(k))
                        is_periodic = bool(same and small)
                        is_per_all = np.zeros(it - 1, bool)
                        is_per_all[it - 2] = is_periodic
                        strict = is_periodic
                        if is_loop and not is_periodic and not periodic_solution_strict:
                            cand = n_viol[:it][~viol_exp[:it]]
                            ok = np.any(cand <= periodic_solution_threshold) if k == 1 else \
                                np.any(cand < periodic_solution_threshold)
                            if ok:
                                is_periodic = True
                                is_per_all = np.zeros(it - 1, bool)
                                is_per_all[0] = True    # consider all guesses
                        if is_periodic and periodic_solution:
                            inx = list(range(int(np.argmax(is_per_all)), it))
                            inx1 = [i for i in inx if not viol_exp[i]]
                            if inx1:
                                inx = inx1
                            vals = max_err[inx] if (strict or not inx1) else n_viol[inx]
                            best = inx[int(np.nanargmin(vals))]
                            bi = hist[best].copy()
                            chosen_periodic, selected = True, best + 1
                            if best < it - 1:
                                used = bi.copy()
                                z, rules_cur = self._path_of(sp + 1, used, y0, shocks[sp], self.tmax(used))
                                cur_trc = first_rule(rules_cur)
                else:
                    changed = False
                    rules_cur = rules_cur[1:]          # Dynare: SS = SS(2:end), rule of the next period
                    cur_trc = first_rule(rules_cur)
                    z = np.vstack([z[1:], self.P @ z[-1]])
                    if z.shape[0] < bi.shape[0]:
                        z = np.vstack([z, self.P @ z[-1]])

            if changed:
                if maxit > algo_truncation:
                    if is_periodic:
                        if not periodic_solution:
                            raise _solver_error(310, sp + 1, maxit)
                    else:
                        raise _solver_error(313 if is_loop else 311, sp + 1, maxit)
                else:
                    bi = hist[-1].copy()
            if used[-1].any():
                raise _solver_error(312, sp + 1, maxit)
            history.append([self.map_regime(used[:, j]) for j in range(k)])
            iters.append(it)
            ss_out.append(cur_trc)
            periodic_flags.append(bool(changed and chosen_periodic))
            diag.append(dict(max_err=max_err[:it].copy(), violates=viol_exp[:it].copy(), n_viol=n_viol[:it].copy(),
                             selected=selected))
            y0 = z[0].copy()
            piecewise[sp] = y0
            bi = np.vstack([bi[1:], np.zeros((1, k), bool)])
        piecewise[S:] = z[1:n_periods - S + 1]

        linear = np.empty((n_periods, n))
        y = init_orig
        for t in range(n_periods):
            y = self.P @ y + (self.Q @ shocks[t] if t < S else 0.0)
            linear[t] = y
        return OccbinResult(piecewise=piecewise + self.ys, linear=linear + self.ys, shocks=shocks_in,
                            regime_history=history, ys=self.ys, iterations=iters, exo_pos=exo_idx,
                            periodic=periodic_flags, diagnostics=diag, ss=ss_out)

    def _path_of(self, period, *a):
        """:meth:`path`; its error with the shock period."""
        try:
            return self.path(*a)
        except OccbinExplosionError as exc:
            raise OccbinExplosionError(f"period {period}: {exc}", period=period) from None

    def _simulate_compiled(self, shocks, shocks_in, exo_idx, n_periods, init, init_regime, init_binding_indicator, o):
        """The loop of ``simulate`` in ``_ckernels/occbin.c`` (:mod:`pydyn.occbin_kernel`), or None: the Python code runs."""
        from . import occbin_kernel as _ok
        core = _ok.core(self)
        if core is None or o["maxit"] < 1 or not np.isfinite(shocks).all():
            return None
        y0 = np.zeros(self.n) if init is None or np.size(init) == 0 else np.asarray(init, float).ravel()
        if y0.size != self.n or not np.isfinite(y0).all():
            return None
        has_max = bool(np.isfinite(o["max_check"]))
        if has_max and o["max_check"] < 1:
            return None
        bi = np.zeros((0, self.k), bool) if init_binding_indicator is None else np.asarray(init_binding_indicator, bool).reshape(-1, self.k)
        maxit = int(o["maxit"])
        try:
            opt = _ok._Opt(maxit, int(o["check_ahead"]), int(has_max), int(o["max_check"]) if has_max else 0, _ok.curb_option(self, o["curb"]),
                           int(bool(o["periodic"])), int(o["threshold"]), int(bool(o["strict"])), int(bool(o["reset_ahead"])),
                           int(bool(o["reset_regime"])), int(o["truncation"]), int(o["flags"]))
            flag, period, r = core.simulate(shocks, y0, n_periods, opt, init_regime, bi)
        except (_ok.GiveUp, TypeError, IndexError):
            return None
        if flag == 314:
            raise OccbinExplosionError(f"period {period}: {self.explosion_text()}", period=period)
        if flag:
            raise _solver_error(flag, period, maxit)
        S = len(shocks)
        regimes = [core.regime(i) for i in r["hist"]]
        diag = [dict(max_err=r["err"][t, :i].copy(), violates=r["viol"][t, :i] != 0, n_viol=r["nviol"][t, :i].copy(), selected=r["selected"][t] or None)
                for t, i in enumerate(r["iters"])]
        res = OccbinResult(piecewise=r["piecewise"] + self.ys, linear=core.linear(shocks, y0, n_periods) + self.ys, shocks=shocks_in,
                           regime_history=[[(list(a), list(b)) for a, b in g] for g in regimes], ys=self.ys, iterations=r["iters"], exo_pos=exo_idx,
                           periodic=[bool(r["periodic"][t]) for t in range(S)], diagnostics=diag, ss=[core.rule(i) for i in r["rule"]])
        res._regimes = regimes
        return res

    # option names of occbin_setup / occbin_solver (JSON keys) -> simulate() keywords
    _MOD_OPTIONS = {
        "simul.periods": ("periods", int),
        "simul.maxit": ("maxit", int),
        "simul.curb_retrench": ("curb_retrench", bool),
        "simul.check_ahead_periods": ("check_ahead_periods", int),
        "simul.max_check_ahead_periods": ("max_check_ahead_periods", int),
        "simul.periodic_solution": ("periodic_solution", bool),
        "simul.periodic_solution_threshold": ("periodic_solution_threshold", int),
        "simul.periodic_solution_strict": ("periodic_solution_strict", bool),
        "simul.reset_check_ahead_periods_in_new_period": ("reset_check_ahead_periods_in_new_period", bool),
        "simul.reset_regime_in_new_period": ("reset_regime_in_new_period", bool),
    }

    def mod_options(self) -> dict:
        """simulate() keywords set by the .mod file's occbin_setup / occbin_solver statements
        (``simul_debug`` is accepted and has no effect). Unset options keep Dynare's defaults."""
        o = {**self.model.options.get("occbin_setup", {}), **self.model.options.get("occbin_solver", {})}
        out = {}
        for key, (kw, typ) in self._MOD_OPTIONS.items():
            if key in o:
                v = o[key]
                out[kw] = (str(v).lower() == "true") if typ is bool and isinstance(v, str) else typ(v)
        # options_.occbin.obc_* = ...; (native lines of the .mod file: the preprocessor rejects unknown options of
        # occbin_setup / occbin_solver): obc_method, obc_horizon, obc_selection, obc_formulation, obc_order, obc_cubature, ...
        # (pydyn.obc_options.SIMULATION_FIELDS); invalid values are errors
        out.update(_op.native_options(self.model))
        mom = _op.native_options(self.model, _op.MOMENT_FIELDS)
        if not mom.pop("obc_moments_periods", 0):      # with obc_moments_periods occbin_solver runs its own simulation for them
            out.update(mom)
        return out

    def run(self, **overrides) -> OccbinResult:
        """Simulate as the .mod file specifies: its shocks(surprise) blocks and the options given
        to occbin_setup / occbin_solver (simul_periods, simul_maxit, simul_curb_retrench,
        simul_check_ahead_periods, simul_max_check_ahead_periods, simul_periodic_solution,
        simul_periodic_solution_threshold, simul_periodic_solution_strict,
        simul_reset_check_ahead_periods, simul_reset_regime_in_new_period). Keyword arguments
        override them."""
        kw = self.mod_options()
        kw.update(overrides)
        return self.simulate(self.surprise_shocks(), **kw)

    def irf(self, impulse, periods=40, baseline_shocks=None, **kw):
        """Piecewise-linear impulse response: simulation with ``impulse`` added to the first
        period's shocks minus the simulation without it. Returns (periods, n_endo).

        Unlike a linear IRF this depends on the size and sign of the impulse and on the baseline.
        See ``irf_occbin`` for Dynare's own definition (shock size, signs, horizon).
        """
        base = np.zeros((1, self.n_exo)) if baseline_shocks is None else np.atleast_2d(np.asarray(baseline_shocks, float)).copy()
        hit = base.copy()
        hit[0] += np.asarray(impulse, float)
        a = self.simulate(hit, periods=periods, **kw)
        b = self.simulate(base, periods=periods, **kw)
        return a.piecewise - b.piecewise

    def irf_occbin(self, periods=40, shocksize=None, exo_names=None, shocksigns=("pos", "neg"),
                   check_ahead_periods=30, maxit=30, init_regime=None, obc_irf=None, obc_irf_replications=None,
                   obc_irf_drop=None, obc_irf_shock_scale=None, obc_irf_around_zero=None, obc_irf_seed=None,
                   obc_irf_shocks=None, **kw):
        """OccBin IRFs as Dynare's ``occbin.irf`` computes them (``t0 = 0``, no smoother).

        For each shock in ``exo_names`` (default all) and each sign: one simulation with
        ``+/- shocksize`` in period 1 and zero shocks for ``periods + 1`` shock periods (Dynare
        passes ``options_.irf + 1`` rows of shocks), minus the simulation without the shock.
        ``shocksize`` defaults to the shock's standard deviation (0.01 if that is below 1e-9) and
        may be a scalar or one value per shock. ``check_ahead_periods`` (30) and ``maxit`` (30) are
        the ``irf`` options, which replace the ``simul`` ones; further keywords (``curb_retrench``,
        ``periodic_solution``...) go to ``simulate``. Returns {(exo_name, sign): {"piecewise": array,
        "linear": array}} with arrays of shape (periods + 1, n_endo) in deviations from steady state.

        ``obc_irf`` (default ``'occbin'``, everything above; also the mod file's ``options_.occbin.obc_irf``): ``'fast'``,
        ``'mean'`` or ``'median'`` are DynareOBC's IRFs (``pydyn.obc_irf.averaged_irfs``; they need ``obc_method='news'``)
        with ``obc_irf_replications`` (50), ``obc_irf_drop`` (100), ``obc_irf_shock_scale`` (1; multiplies the symmetric
        square root of the shock covariance), ``obc_irf_around_zero`` and ``obc_irf_seed``.  Their arrays have ``periods``
        rows (not periods + 1), deviations from DynareOBC's centre, returned as "offset".
        """
        from .obc_irf import averaged_irfs, irf_settings
        native = _op.native_options(self.model, _op.IRF_FIELDS)
        s = irf_settings(obc_irf, obc_irf_replications, obc_irf_drop, obc_irf_shock_scale, obc_irf_around_zero,
                         obc_irf_seed, native)
        if s["method"] != "occbin":
            if shocksize is not None or init_regime is not None:
                raise ValueError("shocksize and init_regime are options of OccBin's IRFs: with obc_irf='fast', 'mean' or "
                                 "'median' the size of the shock is set by obc_irf_shock_scale")
            sim = _op.native_options(self.model)
            sim.update(kw)
            return averaged_irfs(self, periods=periods, exo_names=exo_names, shocksigns=shocksigns, settings=s,
                                 shocks=obc_irf_shocks, **sim)
        given = [k for k, v in dict(obc_irf_replications=obc_irf_replications, obc_irf_drop=obc_irf_drop,
                                    obc_irf_shock_scale=obc_irf_shock_scale, obc_irf_around_zero=obc_irf_around_zero,
                                    obc_irf_seed=obc_irf_seed, obc_irf_shocks=obc_irf_shocks).items() if v is not None]
        if given:
            raise ValueError(f"{', '.join(given)} need obc_irf='fast', 'mean' or 'median' (OccBin's IRFs do not use them)")
        m = self.model
        names = list(m.exo_names if exo_names is None else exo_names)
        idx = [m._ix[nm] for nm in names]
        if shocksize is None:
            size = np.sqrt(np.diag(m.Sigma_e)[idx])
            size[size < 1e-9] = 0.01
        else:
            size = np.atleast_1d(np.asarray(shocksize, float))
            if size.size == 1:
                size = np.repeat(size, len(idx))
        sim = dict(periods=periods, check_ahead_periods=check_ahead_periods, maxit=maxit,
                   init_regime=init_regime, **kw)
        base_shocks = np.zeros((periods + 1, self.n_exo))
        base = self.simulate(base_shocks, **sim)
        out = {}
        for sign in shocksigns:
            for nm, j, sz in zip(names, idx, size):
                sh = base_shocks.copy()
                sh[0, j] += sz if "pos" in sign else -sz
                r = self.simulate(sh, **sim)
                out[(nm, sign)] = {"piecewise": r.piecewise - base.piecewise, "linear": r.linear - base.linear}
        return out

    def surprise_shocks(self):
        """Shock sequence from the model's ``shocks(surprise)`` blocks, shape (max period, n_exo)."""
        m = self.model
        blocks = [st for st in m.options.get("shock_paths", []) if st.get("surprise")]
        if not blocks:
            raise ValueError("model has no shocks(surprise) block")
        last = max(v["period2"] for st in blocks for s in st["surprise_shocks"] for v in s["values"])
        out = np.zeros((last, m.n_exo))
        for st in blocks:
            for s in st["surprise_shocks"]:
                j = m._ix[s["var"]]
                for v in s["values"]:
                    val = v["evaluated"] if "evaluated" in v else np.array([m.eval_expr(v["value"])])
                    np_ = v["period2"] - v["period1"] + 1
                    if val.size not in (1, np_):
                        raise ValueError(f"shocks(surprise): {s['var']} has {val.size} values for {np_} periods")
                    out[v["period1"] - 1:v["period2"], j] = val if val.size == np_ else val[0]
        return out
