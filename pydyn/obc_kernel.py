# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""Python side of ``_ckernels/obc.c``: the news-shock method's problems for many simulated states, and the particle filter's search.

Used in the default mode only (``reflapack.regroup()``): the iterations are those of the Python code, the order of the sums is not.  None
from any function here means that the Python code has to run."""
from __future__ import annotations

import ctypes
import os
import weakref

import numpy as np

from . import _ckernel as _ck
from . import reflapack as _rl

_i, _d, _vp, _q = ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_int64
_ready = [None]
MAX_WEDGES, MAX_PERIODS, MAX_DIM = 256, 512, 32


def library():
    if not _rl.regroup() or os.environ.get("PYDYN_OBC_KERNEL", "1") == "0":
        return None
    if _ready[0] is None:
        L = _ck.lib()
        if L is not None:
            L.pydyn_obc_set.restype = None
            L.pydyn_obc_set.argtypes = [_vp]
            L.pydyn_obc_set(ctypes.cast(_ck._numpy_blas().scipy_dgesv_64_, _vp))
            B = _ck._numpy_blas()
            names = ("scipy_cblas_dgemm64_", "scipy_dsyevd_64_")
            if not all(hasattr(B, k) for k in names):
                _ready[0] = False
                return None
            L.pydyn_enkf_set.restype = None
            L.pydyn_enkf_set.argtypes = [_vp] * 2
            L.pydyn_enkf_set(*[ctypes.cast(getattr(B, k), _vp) for k in names])
            L.pydyn_obc_new.restype = _vp
            L.pydyn_obc_new.argtypes = [_i, _i, _vp, _d] + [_i] * 5 + [_vp] * 3 + [_i]
            L.pydyn_obc_free.restype = None
            L.pydyn_obc_free.argtypes = [_vp]
            L.pydyn_obc_affine.restype = None
            L.pydyn_obc_affine.argtypes = [_vp, _i, _i] + [_vp] * 6
            L.pydyn_obc_solve.restype = _i
            L.pydyn_obc_solve.argtypes = [_vp, _i, _vp, _vp, _vp, _vp]
            L.pydyn_obc_sides.restype = _q
            L.pydyn_obc_sides.argtypes = [_vp] + [_i] * 5 + [_vp] * 9 + [_d] + [_vp] * 3
            L.pydyn_obc_simulate.restype = _i
            L.pydyn_obc_simulate.argtypes = [_vp, _vp, _i, _i] + [_vp] * 11
            L.pydyn_obc_first_order.restype = _i
            L.pydyn_obc_first_order.argtypes = [_vp] + [_i] * 3 + [_vp] * 6 + [_i, _i] + [_vp] * 5
            L.pydyn_obc_observe.restype = None
            L.pydyn_obc_observe.argtypes = [_vp] + [_i] * 4 + [_vp] * 10
            L.pydyn_obc_draw.restype = None
            L.pydyn_obc_draw.argtypes = [_i, _i] + [_vp] * 5 + [_d] * 3 + [_vp] * 5
        _ready[0] = L or False
    return _ready[0] or None


class Solver:
    """The factorised blocks of one matrix M (``solve_active_set_batch``) or of the regime formulation ``rb`` (with ``core``, the compiled
    conditions of :mod:`pydyn.occbin_kernel`)."""

    def __init__(self, L, M, ns, scale, rb=None, core=None, cvmap=None):
        self.L, self.core, self.jb, self.functions = L, core, None, None
        if rb is None:
            M = np.ascontiguousarray(M, float)
            self.h = L.pydyn_obc_new(M.shape[0], ns, M.ctypes.data, float(scale), 0, 0, 0, 0, 0, None, None, None, 0)
        else:
            M = np.ascontiguousarray(np.vstack([rb.R, rb._Wcv]))
            ys = np.ascontiguousarray(rb.ob.ys[rb._cv], float)
            self.jb = np.ascontiguousarray(rb._jb, np.int32)
            self.h = L.pydyn_obc_new(M.shape[0], ns, M.ctypes.data, float(scale), 1, rb.T, rb.N, len(rb.cols), len(rb._cv), core.h, cvmap.ctypes.data,
                                     ys.ctypes.data, len(cvmap))
            self.functions = _affine(core, cvmap, ys)
            if self.functions is not None:
                cf, f0, fb, fr, sb, sr = self.functions
                L.pydyn_obc_affine(self.h, len(fb), len(f0), *[x.ctypes.data for x in (cf, f0, fb, fr, sb, sr)])
        self.nr, self.ns = M.shape[0], ns

    def __del__(self):
        if getattr(self, "h", None):
            self.L.pydyn_obc_free(self.h)
            self.h = None

    def solve(self, Q):
        """(wedges (ns, R), solved (R,)) for the inputs ``Q`` (nr, R).  ``self.beyond`` (R,): the guesses ended in a regime change after the horizon."""
        Q = np.ascontiguousarray(Q, float)
        R = Q.shape[1]
        W, ok = np.empty((self.ns, R)), np.empty(R, np.uint8)
        self.L.pydyn_obc_solve(self.h, R, Q.ctypes.data, None if self.jb is None else self.jb.ctypes.data, W.ctypes.data, ok.ctypes.data)
        self.beyond = ok == 2
        return W, ok == 1


def _affine(core, cvmap, ys):
    """The conditions as signs of affine functions of the condition variables (deviations, in the solver's order): ``(coefficients (nf, k), values at the
    steady state, function and sign of every bind condition, of every relax condition (-1: none))``, or None."""
    code, cst, ops = core.program
    k, at, sides = len(ys), 0, []
    for _ in range(6 * (len(ops) // 2)):
        nop, stack = int(code[at]), []
        at += 1
        for _l in range(nop):
            op, a, c = (int(v) for v in code[at:at + 3])
            at += 3
            if op == 0:
                stack.append((np.eye(k)[cvmap[a]], ys[cvmap[a]]))
            elif op == 1:
                stack.append((np.zeros(k), cst[c]))
            elif op == 6:
                stack.append(tuple(-v for v in stack.pop()))
            elif op == 7:
                return None
            else:
                (cy, y), (cx, x) = stack.pop(), stack.pop()
                if op in (2, 3):
                    s = 1.0 if op == 2 else -1.0
                    stack.append((cx + s * cy, x + s * y))
                elif op == 4 and not cy.any():
                    stack.append((cx * y, x * y))
                elif op == 4 and not cx.any():
                    stack.append((cy * x, x * y))
                elif op == 5 and not cy.any() and y != 0:
                    stack.append((cx / y, x / y))
                else:
                    return None
        sides.append(stack[-1] if stack else None)
    fun, out = [], [[], [], [], []]                                                # out: functions and signs, bind and relax
    for j in range(len(ops) // 2):
        for i, op in enumerate(ops[2 * j:2 * j + 2]):
            if not op:
                out[2 * i].append(-1)
                out[2 * i + 1].append(1.0)
                continue
            (ca, a), (cb, b) = sides[6 * j + 2 * i:6 * j + 2 * i + 2]
            c, f = ca - cb, float(a - b)
            if not np.isfinite(f) or abs(f) <= 1e-9 * max(abs(a), abs(b)) or not c.any():     # (the steady state at the bound: no scale)
                return None
            sign = 1.0 if op in (1, 3) else -1.0                                   # <, <=: where the function is negative
            for l, (c1, f1) in enumerate(fun):
                r = f / f1
                if np.abs(c - r * c1).max() <= 1e-15 * np.abs(c).max():
                    out[2 * i].append(l)
                    out[2 * i + 1].append(sign * np.sign(r))
                    break
            else:
                out[2 * i].append(len(fun))
                out[2 * i + 1].append(sign)
                fun.append((c, f))
    return (np.array([c for c, _ in fun]), np.array([f for _, f in fun]), np.array(out[0], np.int32), np.array(out[2], np.int32), np.array(out[1], float),
            np.array(out[3], float))


def lcp(M, ns, scale, cache):
    """The :class:`Solver` of ``M``, kept in ``cache`` (a dict valid for this matrix only)."""
    L = library()
    if L is None or not 1 <= ns <= MAX_WEDGES or M.shape[1] != ns:
        return None
    got = cache.get("_kernel")
    if got is None:
        got = cache["_kernel"] = Solver(L, M, ns, scale)
    return got


def regime(rb):
    """The :class:`Solver` of a ``RegimeOBC``, or None."""
    L = library()
    if L is None:
        return None
    if "_ck_solver" not in rb.__dict__:
        from . import occbin_kernel as _ok
        core, nws = _ok.core(rb.ob), len(rb.cols) * rb.T
        got = None
        if core is not None and nws <= MAX_WEDGES and rb.N <= MAX_PERIODS and len(rb._cv) <= 60:
            at = {int(v): i for i, v in enumerate(rb._cv)}
            cols = _ok._programs(rb.ob.model)[0]
            if all(int(c) in at for c in cols):
                if "_rscale" not in rb.__dict__:
                    rb._rscale = float(np.abs(rb.R).max())
                got = Solver(L, None, nws, rb._rscale, rb, core, np.array([at[int(c)] for c in cols], np.int32))
        rb._ck_solver = got
    return rb._ck_solver


def off() -> str:
    """Why :func:`library` gives None."""
    if _rl.exact():
        return "Octave mode"
    for k in ("PYDYN_REGROUP", "PYDYN_OBC_KERNEL", "PYDYN_CKERNEL"):
        if os.environ.get(k) == "0":
            return f"{k}=0"
    return "the compiled kernels are not available"


def why_not(h) -> str:
    """In words, why there is no compiled solver for the transition ``h`` (after ``lcp`` or ``regime`` gave None)."""
    if library() is None:
        return ""
    nws = h.nws if h.news is not None else len(h.rb.cols) * h.rb.T
    if nws > MAX_WEDGES:
        return f" ({nws} wedges, i.e. switched equations times the horizon; the limit is {MAX_WEDGES})"
    if h.news is None:
        from . import occbin_kernel as _ok
        if _ok.core(h.rb.ob) is None:
            return f" ({_ok.why_not(h.rb.ob)})"
        if h.rb.N > MAX_PERIODS:
            return f" ({h.rb.N} periods of the anticipated path; the limit is {MAX_PERIODS})"
        return " (the conditions of the constraints use variables that the solver does not follow)"
    return ""


def _inputs(h):
    """The solver's inputs as an affine map of z = (y1 + y2, distinct products of the states, past news shocks): (G, constant, rows of the
    current period, their coefficients on last period's total and on the shocks).  Regime formulation: the residuals of the switched
    equations over the horizon, block by block, then the condition variables period by period."""
    if h.news is not None:
        return h._Gz, h._q0, h._row0, h.aC, h.aJ
    N, T, nb, kk = h.N, h.T, h.nb, len(h.rb._cv)
    rows = np.concatenate([b * N + np.arange(T) for b in range(nb)] + [(nb * N + N * np.arange(kk)[None, :] + np.arange(N)[:, None]).ravel()])
    const = h._c0all[rows].copy()
    const[:nb * T] += np.repeat(h._a0b, T)
    return h._Gall[rows], const, np.arange(nb) * T, h._aCb, h._aJb


class _Inputs(ctypes.Structure):
    _fields_ = [(k, _i) for k in ("nu", "ns", "n0", "nd")] + [(k, _vp) for k in ("Zu", "add0", "x", "G", "Gt", "q0", "lin", "K", "KT", "Gft", "d0", "linf", "Kf", "Hf", "row0")]


class Search:
    """The inputs of the solver and the observables of ``obc_pf._Local`` as quadratic functions of the standardised shocks z of every
    particle: ``q(z) = qc + QL z + z' H z / 2`` with ``qc`` and ``QL`` affine in the particle's state and ``H`` the same for all."""

    def __init__(self, loc, L):
        h, k = loc.h, loc.k
        self._loc, self.L = weakref.ref(loc), L                     # (loc keeps this object: no cycle, the memory goes with loc)
        n, ns = loc.tr.n, len(h.ist)
        self.two = h.order == 2
        if loc.regime:
            self.solver = regime(h.rb)
            if self.solver is None:
                raise NotImplementedError
        else:
            self.solver = lcp(h.news.Mo, h.nws, h.news._mscale, h._fac_cache)
            if self.solver is None:
                raise NotImplementedError
        G, const, row0, aC, aJ = _inputs(h)
        nr = self.nr = G.shape[0]
        Gv, Gx = G[:, :n], G[:, n:G.shape[1] - n]
        self.used = np.flatnonzero((G != 0).any(axis=0))             # columns that are not exactly zero
        G = np.ascontiguousarray(G[:, self.used])
        self.const, self.row0, self.aC = const, np.asarray(row0, int), aC
        lin = (Gv @ loc.gB).T                                        # (k, nr)
        lin[:, self.row0] += (aJ @ loc.B).T
        self.lin = lin
        H = np.zeros((k, k, nr))
        self.K = None
        p = loc.V0o.shape[0]
        OQ = np.zeros((p, k, k))
        if self.two:
            sB, F, iu, ju = loc.sB, h.ghxs, h._iu, h._ju
            K = np.empty((k, nr, ns))
            for j in range(k):
                K[j] = Gv @ loc.xu[:, :, j] + Gx @ (sB[iu, j][:, None] * F[ju] + F[iu] * sB[ju, j][:, None])
                for m in range(k):
                    H[j, m] = Gv @ loc.quad[:, j, m] + Gx @ (sB[iu, j] * sB[ju, m] + sB[iu, m] * sB[ju, j])
            self.K = np.ascontiguousarray(K.reshape(k * nr, ns).T)
            OQ = np.ascontiguousarray(loc.pick(loc.quad))
            self.OK = np.ascontiguousarray(loc.pick(loc.xu).transpose(0, 2, 1).reshape(p * k, ns).T)        # (ns, p k)
        self.H, self.OQ = np.ascontiguousarray(H), OQ
        self.OL0 = np.ascontiguousarray(loc.pick(loc.gB))
        self.V0o = np.ascontiguousarray(loc.V0o)
        # the inputs, and those of the functions of the path (affine conditions), as pydyn's inp_t
        one = np.zeros((1, 1))
        fun, nd = self.solver.functions, 0
        Gft = d0 = linf = Kf = Hf = one
        K = one if self.K is None else self.K
        if fun is not None:
            N, kv, nd = h.N, len(h.rb._cv), len(fun[1]) * h.N

            def path(A):                                             # (..., nr) -> (..., nd)
                return np.einsum("fv,...tv->...ft", fun[0], A[..., h.nws:].reshape(A.shape[:-1] + (N, kv))).reshape(A.shape[:-1] + (nd,))
            Gft, d0, linf, Hf = path(G.T), path(const) + np.repeat(fun[1], N), path(lin), path(H)
            if self.two:
                Kf = path(K.reshape(ns, k, nr)).reshape(ns, k * nd)
        self.arrays = [np.ascontiguousarray(x, float) for x in (G, G.T, const, lin, K, K.T, Gft, d0, linf, Kf, Hf)] + [np.ascontiguousarray(row0, np.int32)]
        self.inp = _Inputs(self.used.size, ns, len(self.arrays[-1]), nd, None, None, None, *[x.ctypes.data for x in self.arrays])

    @property
    def loc(self):
        return self._loc()

    def _particles(self):
        """The inputs of the particles given to ``_Local.prepare`` (in ``self.inp``), and their (oc, OL); OL without a dimension for the particles
        at order 1."""
        loc, h, k, p = self.loc, self.loc.h, self.loc.k, self.loc.V0o.shape[0]
        x1c, N = loc.y1c[h.ist], loc.vc.shape[1]
        Z = np.vstack([loc.vc] + ([x1c[h._iu] * x1c[h._ju]] if self.two else []) + [loc.o_pre])
        x = np.ascontiguousarray(loc.x1.T)
        self.given = np.ascontiguousarray(Z[self.used].T), np.ascontiguousarray((self.aC @ loc.prev).T), x
        self.inp.Zu, self.inp.add0, self.inp.x = (a.ctypes.data for a in self.given)
        OL = self.OL0
        if self.two:
            OL = np.empty((N, p * k))
            np.dot(x, self.OK, out=OL)
            OL += self.OL0.ravel()
        return np.ascontiguousarray((loc.pick(loc.vc) + (loc.o_pre[loc.obs] if loc.C is None else loc.offset(np.arange(N)))).T), OL

    def observe(self, z):
        """The observables (p, N) at the shocks ``z`` (k, N), and where the solver found a solution without its complete search."""
        loc, s = self.loc, self.solver
        k, N = z.shape
        if loc.inputs is None:
            loc.inputs = self._particles()
        oc, OL = loc.inputs
        p = loc.V0o.shape[0]
        z, out, ok = np.ascontiguousarray(z, float), np.empty((p, N)), np.empty(N, np.uint8)
        self.L.pydyn_obc_observe(s.h, N, p, k, loc.h.order, ctypes.byref(self.inp), *[x.ctypes.data for x in (self.H, oc, OL, self.OQ, self.V0o)],
                                 None if s.jb is None else s.jb.ctypes.data, z.ctypes.data, out.ctypes.data, ok.ctypes.data)
        return out, ok != 0

    def __call__(self, y, Li, iterations):
        """``obc_pf._sides`` for the particles given to ``_Local.prepare``."""
        loc, h, k, p = self.loc, self.loc.h, self.loc.k, self.loc.V0o.shape[0]
        oc, OL = self._particles()
        N = oc.shape[0]
        logZ = np.full((N, 2), -np.inf)
        mean, cov = np.zeros((N, 2, k)), np.tile(np.eye(k), (N, 2, 1, 1))
        const = np.log(np.diag(Li)).sum() - 0.5 * p * np.log(2 * np.pi)
        Li, y = np.ascontiguousarray(Li, float), np.ascontiguousarray(y, float)
        s = self.solver
        a = [ctypes.addressof(self.inp)] + [x.ctypes.data for x in (self.H, oc, OL, self.OQ, self.V0o, Li, y)]
        loc.nsolve += self.L.pydyn_obc_sides(s.h, N, p, k, h.order, int(iterations), *a, None if s.jb is None else s.jb.ctypes.data, float(const),
                                             logZ.ctypes.data, mean.ctypes.data, cov.ctypes.data)
        return logZ, mean, cov


def search(loc):
    """The :class:`Search` of an ``obc_pf._Local``, or None."""
    L = library()
    if L is None or loc.k > MAX_DIM or loc.V0o.shape[0] > MAX_DIM or loc.k < 1 or loc.tr.n_c != 1:
        loc.tr.declined = off() if L is None else f"{loc.V0o.shape[0]} observed series and {loc.k} shocks; the limit is {MAX_DIM} for each"
        return None
    try:
        return Search(loc, L)
    except NotImplementedError:
        loc.tr.declined = "the compiled solver of the constraints is not available for this model" + why_not(loc.h)
        return None


def draw(anc, comp, mean, cov, mix, scale, dof, eta, chi):
    """The shocks of one period of the particle filter and their densities: ``(z (k, N), log prior density, log mixture density)``, or None."""
    from scipy.special import gammaln
    L = library()
    k, N = eta.shape
    if L is None or not 1 <= k <= MAX_DIM:
        return None
    cst = -0.5 * k * np.log(2 * np.pi)
    if np.isfinite(dof):
        cst = gammaln(0.5 * (dof + k)) - gammaln(0.5 * dof) - 0.5 * k * np.log(dof * np.pi)
    a = [np.ascontiguousarray(x, t) for x, t in ((anc, np.int64), (comp, np.int64), (mean, float), (cov, float), (mix, float), (eta, float), (chi, float))]
    z, lp, lq = np.empty((k, N)), np.empty(N), np.empty(N)
    p = [x.ctypes.data for x in a]
    L.pydyn_obc_draw(N, k, *p[:5], float(scale), float(dof), float(cst), p[5], p[6], z.ctypes.data, lp.ctypes.data, lq.ctypes.data)
    return z, lp, lq


class _Ho(ctypes.Structure):
    _fields_ = [(k, _i) for k in ("n", "ns", "nx", "order", "np", "ng", "nc", "ni", "n3", "n3c")] + [
        (k, _vp) for k in ("cub", "ghx", "ghu", "quad", "ghs2", "P", "G", "q0", "aC", "aJ", "V0", "ys", "ist", "ov", "pc", "gc", "row0")]


class Path:
    """The periods of ``HigherOrderNews.simulate`` without cubature (one simulation)."""

    def __init__(self, h):
        L = library()
        self.solver = None if L is None or not h.ist.size or "news_shocks" in h.__dict__ else regime(h.rb) if h.news is None else \
            lcp(h.news.Mo, h.nws, h.news._mscale, h._fac_cache)
        if self.solver is None:
            return
        n, ns, nx = h.n, len(h.ist), h.ob.n_exo
        col = lambda A: np.ascontiguousarray(np.asarray(A, float).T)                    # noqa: E731 - by columns
        G, q0, row0, aC, aJ = _inputs(h)
        pc, gc = np.flatnonzero((h.ob.P != 0).any(axis=0)), np.flatnonzero((G != 0).any(axis=0))
        ni = h._iu.size if h.order >= 2 else 0
        quad = col(np.hstack([h.ghxx_s, h.ghuu, 2 * h.ghxu])) if h.order >= 2 else np.zeros((1, 1))
        n3 = h._m3.size if h.order == 3 else 0
        cub = col(np.hstack([h.ghxx, h.ghxu, h.ghxxx_s / 6.0, h.ghuuu / 6.0, 0.5 * h.ghxxu, 0.5 * h.ghxuu, 0.5 * h.ghxss, 0.5 * h.ghuss])) if n3 else np.zeros((1, 1))
        dbl = [cub, col(h.ghx), col(h.ghu), quad, np.ascontiguousarray(h.ghs2 if h.order >= 2 else np.zeros(n), float), col(h.ob.P[:, pc]), col(G[:, gc]),
               np.ascontiguousarray(q0, float), np.ascontiguousarray(aC, float), np.ascontiguousarray(aJ, float),
               col((h.rb if h.news is None else h.news)._V0),
               np.ascontiguousarray(h.ob.ys, float)]
        ints = [np.ascontiguousarray(x, np.int32) for x in (h.ist, h.ov, pc, gc, row0)]
        self.keep = dbl, ints
        self.c = _Ho(n, ns, nx, h.order, pc.size, gc.size, len(row0), ni, n3, cub.shape[0] if n3 else 0, *[x.ctypes.data for x in dbl + ints])

    def run(self, t, shocks, state, out, active=None):
        """Periods from ``t`` on; ``state`` (y1, y2, y3, o, total) and ``out`` (with, without the bound, wedges) are written in place.  The period
        that the active-set iteration leaves open, or the number of periods."""
        return self.solver.L.pydyn_obc_simulate(self.solver.h, ctypes.byref(self.c), t, len(shocks), shocks.ctypes.data,
                                                *[x.ctypes.data for x in (*state, *out)], None if self.solver.jb is None else self.solver.jb.ctypes.data,
                                                None if active is None else active.ctypes.data)


class FirstOrder:
    """The shock periods of ``NewsOBC.simulate`` / ``RegimeOBC.simulate``; ``solver`` is None when the Python code has to run."""

    def __init__(self, nb, regimes):
        L = library()
        self.solver = None
        if L is None or "_step" in nb.__dict__:
            return
        self.solver = regime(nb) if regimes else lcp(nb.Mo, nb.n_c * nb.T, nb._mscale, nb.__dict__.setdefault("_ck_cache", {}))
        if self.solver is None:
            return
        ob = nb.ob
        Qx = np.vstack([nb._Ax, nb._Bx]) if regimes else nb._Qx
        q0 = np.concatenate([nb.a0, np.zeros(len(nb._Bx))]) if regimes else nb.q0
        self.keep = [np.ascontiguousarray(nb._st, np.int32)] + [np.ascontiguousarray(x, float) for x in (np.hstack([nb._Ps, ob.Q]).T, Qx.T, q0, nb._V0.T)]
        self.dims = ob.n, len(nb._st), ob.n_exo

    def run(self, t, shocks, y0, Y, wedges, active):
        """Periods from ``t`` on after the state ``y0``: the period left open, or their number.  ``Y``, ``wedges``, ``active`` are written."""
        s = self.solver
        y0 = np.ascontiguousarray(y0, float)
        return s.L.pydyn_obc_first_order(s.h, *self.dims, *[x.ctypes.data for x in self.keep], None if s.jb is None else s.jb.ctypes.data, t, len(shocks),
                                         *[x.ctypes.data for x in (shocks, y0, Y, wedges, active)])
