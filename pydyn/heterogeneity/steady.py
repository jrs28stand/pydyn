# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Port of matlab/+heterogeneity/compute_steady_state.m and of mex/sources/heterogeneity/{compute_steady_state_tensor,
# utils/{time_iteration_tensor,aggregate_residuals_tensor,calibration,broyden_solver,fischer_burmeister}}.f08 of Dynare 7.2
# (Copyright (C) 2025-2026 Dynare Team, author Normann Rion, GPL-3.0-or-later), modified in 2026.
"""``heterogeneity.compute_steady_state``: policies by time iteration (a trust-region solver at every grid point, bounds in the
Fischer-Burmeister form), the distribution by forward iteration, and free parameters by Broyden's method on the target equations.

The step over all grid points is compiled (``_ckernels/hank.c``); :func:`sweep_numpy` does it for all points at once in numpy."""
from __future__ import annotations

import ctypes
import os

import numpy as np

from .. import _ckernel, reflapack as _rl
from .._parallel import cpu_count
from ..matlab import Cell, MatlabError, Struct, _F, is_num, ret
from . import kernels as K
from ..dynare_bugs import dynare_bug
from .load import load, refuse_nan

_vp, _i, _d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double


#: grid points per thread below which another thread is not worth starting
_POINTS_PER_THREAD = 2000


def threads(points):
    """How many threads take one step of the time iteration: one per core for large grids (``PYDYN_PARALLEL=0``: one).  The results do not depend on it."""
    if os.environ.get("PYDYN_PARALLEL", "1") == "0":
        return 1
    return max(1, min(cpu_count(), points // _POINTS_PER_THREAD))


class _Tape(ctypes.Structure):
    _fields_ = [("n", _i), ("ins", _vp), ("nout", _i), ("reg", _vp), ("pos", _vp)]


class _Model(ctypes.Structure):
    _fields_ = [(k, _i) for k in ("nh", "no", "nmult", "nx", "ns", "Ne", "Na", "nlev", "maxiter", "lap64")] + \
        [(k, _d) for k in ("tolx", "tolf", "factor")] + [(k, _vp) for k in ("state", "mult", "eq", "eqinv", "btype", "dims")] + \
        [(k, _vp) for k in ("lb", "ub", "grids", "sm", "mu")] + [("r", _vp), ("ryh", _i), ("rxh", _i)] + \
        [(k, _vp) for k in ("aux", "resid", "jac", "gesv", "gelsd")]


def _es(v, w, d):
    """The Fortran format ESw.d."""
    if v != v:
        return "NaN".rjust(w)
    if np.isinf(v):
        return ("Infinity" if w >= 8 else "Inf").rjust(w) if v > 0 else ("-Infinity" if w >= 9 else "-Inf").rjust(w)
    m, e = f"{v:.{d}E}".split("E")
    e = int(e)
    return (f"{m}E{e:+03d}" if abs(e) < 100 else f"{m}{e:+04d}").rjust(w)


class Household:
    """The agents' problem for given parameters and aggregates."""

    def __init__(self, H, A, lb, ub, o):
        self.H, self.A, self.o = H, A, o
        no = H.n_orig
        self.lb, self.ub = lb[:no].copy(), ub[:no].copy()
        fl, fu = np.isfinite(self.lb), np.isfinite(self.ub)
        self.btype = np.where(fl & fu, 3, np.where(fl, 1, np.where(fu, 2, 0))).astype(np.int32)
        self._tapes()
        self.lib = K.lib()
        self.threads = threads(A["Nsp"])

    def _tapes(self):
        H, e = self.H, self.H.equations
        b, nh, no = e.het, H.nh, H.n_orig
        yh, xh = b.first["yh"], b.first["xh"]
        mult, varying = {nh + 1 + i for i in H.mult}, {"yh", "xh"}
        self.fixed = [q for q in b.ins if not (b.deps[q[1]] & varying)]            # the same at every point
        done = {q[1] for q in self.fixed}
        self.aux = []
        for out in (e.het_aux if H.set_auxiliary else []):                          # Dynare sets the multipliers to zero afterwards
            keep = [(i - 1, r) for i, r in out.items() if i not in mult]
            self.aux.append((b.tape([r for _, r in keep], done), np.array([i for i, _ in keep], np.int32)))
        # what the first level computes from the choices of the point holds when the residuals are evaluated
        late = set(range(yh + 2 * nh, yh + 3 * nh)) | set(range(xh, xh + H.nx)) | {yh + int(i) for _, p in self.aux for i in p}
        known = done | ({q[1] for q in self.aux[0][0].list if not (b.deps[q[1]] & late)} if self.aux else set())
        eq = H.eq[:no] + 1
        self.resid = b.tape([e.het_resid[i] for i in eq], known)
        known = known | {q[1] for q in self.resid.list}
        inv = np.empty(nh, int)
        inv[H.eq] = np.arange(nh)
        regs, pos = [], []
        for k, (i, j) in enumerate(zip(H.g1_row, H.g1_col)):
            i, j = inv[i - 1], j - 1 - nh
            if i < no and (0 <= j < no or nh <= j < 2 * nh):
                regs.append(e.het_g1[k + 1])
                pos.append(i + nh * j)
        self.jac, self.jac_pos = b.tape(regs, known), np.array(pos, np.int32)
        used = {n for t in (self.resid, self.jac, *[t for t, _ in self.aux]) for r in t.out for n in b.deps[r]}
        self.uses_paramsh = "paramsh" in used

    def registers(self, y, params):
        """The register file for these aggregates and parameters (the MEX file hands M_.params to paramsh and y to steady_state)."""
        b = self.H.equations.het
        r = self.resid.registers(y=y, x=self.A["x"], params=params, steady_state=y, paramsh=params)
        from .tape import Tape
        t = Tape(b, self.fixed, [])
        if self.lib is not None:
            z = np.zeros(1, np.int32)
            self.lib.pydyn_hk_eval(len(t.ins), t.ins.ctypes.data, r.ctypes.data, 1, 0, z.ctypes.data, None, 0, z.ctypes.data, None)
            return r
        reg = [np.float64(v) for v in r]
        t.run_numpy(reg)
        return reg

    def _struct(self, r):
        """The ``hk_model`` of hank.c; keeps what it points to."""
        H, A, o = self.H, self.A, self.o
        keep = self.keep = []

        def p(a, t=float):
            a = np.asfortranarray(np.array(a, t))
            keep.append(a)
            return a.ctypes.data

        def tapes(*ts):
            arr = (_Tape * max(len(ts), 1))()
            for k, (t, pos) in enumerate(ts):
                keep.extend([t.ins, t.out, pos])
                arr[k] = _Tape(len(t.ins), t.ins.ctypes.data, len(t.out), t.out.ctypes.data, pos.ctypes.data)
            keep.append(arr)
            return ctypes.addressof(arr)
        b = H.equations.het
        no = H.n_orig
        exact = _rl.exact()
        if exact:
            lap = _rl._LIBS[1]
            gesv, gelsd = (ctypes.cast(getattr(lap, n), _vp).value for n in ("dgesv_", "dgelsd_"))
        else:
            gesv, gelsd = None, ctypes.cast(_ckernel._numpy_blas().scipy_dgelsd_64_, _vp).value
        S = _Model(nh=H.nh, no=no, nmult=len(H.mult), nx=H.nx, ns=len(H.states), Ne=A["Ne"], Na=A["Nsp"] // A["Ne"],
                   nlev=len(self.aux), maxiter=int(o["solver_max_iter"]), lap64=0 if exact else 1, tolx=float(o["solver_tolx"]),
                   tolf=float(o["solver_tolf"]), factor=float(o["solver_factor"]), state=p(H.state_var, np.int32), mult=p(H.mult, np.int32),
                   eq=p(np.arange(no), np.int32), eqinv=None, btype=p(self.btype, np.int32), dims=p(A["pol_dims"], np.int32), lb=p(self.lb),
                   ub=p(self.ub), grids=p(np.concatenate(A["pgrid"])), sm=p(A["sm"]), mu=p(A["Mu"]), r=r.ctypes.data, ryh=b.first["yh"],
                   rxh=b.first["xh"], aux=tapes(*self.aux), resid=tapes((self.resid, np.arange(no, dtype=np.int32))),
                   jac=tapes((self.jac, self.jac_pos)), gesv=gesv, gelsd=gelsd)
        keep.append(r)
        return S

    def prepare(self, y, params):
        self.r = self.registers(y, params)
        if self.lib is not None:
            self.S = self._struct(self.r)

    def sweep(self, old, stop):
        """One step of the time iteration: (new policies, 0 or the number of the point that failed, its exit code)."""
        if self.lib is None:
            return sweep_numpy(self, old, stop)
        new, code, nfail = np.empty_like(old), ctypes.c_int(0), ctypes.c_int64(0)
        at = self.lib.pydyn_hk_sweep(ctypes.addressof(self.S), old.ctypes.data, new.ctypes.data, 1 if stop else 0, ctypes.addressof(code),
                                     ctypes.addressof(nfail), self.threads, len(self.r))
        return new, at, code.value


# ---------------------------------------------------------------------------------------------- the numpy version of the step
def _fb(a, b):
    return a + b - np.sqrt(a * a + b * b + 1e-14)


def _fb_d(a, b):
    r = np.sqrt(a * a + b * b + 1e-14)
    return 1 - a / r, 1 - b / r


def sweep_numpy(P, old, stop):
    """``solve_household_all_points`` for all points together: the trust-region iterations run on the points that are not done."""
    H, A, o = P.H, P.A, P.o
    b, nh, no, ns = H.equations.het, H.nh, H.n_orig, len(H.states)
    N, Ne, sm, dims, btype = A["Nsp"], A["Ne"], A["sm"], A["pol_dims"], P.btype
    W = np.tensordot(old.reshape(nh, Ne, -1, order="F"), A["Mu"], axes=(1, 1))            # nh x states x shocks
    W = np.moveaxis(W, 2, 1).reshape(nh, N, order="F")
    r_yh, r_xh = b.first["yh"], b.first["xh"]

    def put(reg, yh, points):
        for i in range(3 * nh):
            reg[r_yh + i] = yh[i]
        for i in range(H.nx):
            reg[r_xh + i] = sm[i, points]

    def residual(x, pt):
        m = len(pt)
        yh, reg = np.zeros((3 * nh, m)), list(P.r)
        yh[H.state_var], yh[nh:nh + no] = sm[H.nx:, pt], x
        put(reg, yh, pt)
        if P.aux:
            t, pos = P.aux[0]
            t.run_numpy(reg)
            for q, i in zip(t.out, pos):
                reg[r_yh + i] = yh[i] = np.broadcast_to(reg[q], (m,))
        ind, w = np.empty((m, ns), np.int32), np.empty((m, ns))
        invh = np.empty((m, ns))
        for k in range(ns):
            ind[:, k], w[:, k] = K.bracket(A["pgrid"][k], x[H.state_var[k]])
            invh[:, k] = 1 / (A["pgrid"][k][ind[:, k] + 1] - A["pgrid"][k][ind[:, k]])
        stride = np.concatenate([[1], np.cumprod(dims[:-1])]).astype(int)
        nx, D = np.zeros((nh, m)), np.zeros((nh, ns, m))
        for t in range(1 << ns):
            hi = np.array([t >> k & 1 for k in range(ns)])
            f = np.where(hi, 1 - w, w)
            l = ((ind + hi) * stride).sum(1) * Ne + pt % Ne
            V = W[:, l]
            nx += np.prod(f, axis=1) * V
            for k in range(ns):
                D[:, k] += (1 if hi[k] else -1) * invh[:, k] * np.prod(np.delete(f, k, 1), axis=1) * V
        for i in range(nh):
            reg[r_yh + 2 * nh + i] = nx[i]
        P.resid.run_numpy(reg)
        F = np.array([np.broadcast_to(reg[q], (m,)) for q in P.resid.out])
        f = np.empty_like(F)
        for i, bt in enumerate(btype):
            lo, up = x[i] - P.lb[i], P.ub[i] - x[i]
            f[i] = -F[i] if bt == 0 else _fb(lo, F[i]) if bt == 1 else _fb(up, -F[i]) if bt == 2 else _fb(lo, _fb(up, -F[i]))
        return f, (F, D, reg)

    def jacobian(x, ctx):
        F, D, reg = ctx
        m = x.shape[1]
        P.jac.run_numpy(reg)
        J = np.zeros((2 * nh * nh, m))
        for q, i in zip(P.jac.out, P.jac_pos):
            J[i] = reg[q]
        J = J.reshape(nh, nh, 2, m, order="F")
        a = J[:, :, 0]
        for k in range(ns):
            a[:, H.state_var[k]] += np.einsum("ijm,jm->im", J[:, :, 1], D[:, k])
        a, out = a[:no, :no], np.empty((no, no, m))
        for i, bt in enumerate(btype):
            I = np.zeros((no, 1))
            I[i] = 1
            lo, up = x[i] - P.lb[i], P.ub[i] - x[i]
            if bt == 0:
                out[i] = -a[i]
            elif bt == 1:
                da, db = _fb_d(lo, F[i])
                out[i] = da * I + db * a[i]
            else:
                da, db = _fb_d(up, -F[i])
                out[i] = -da * I - db * a[i]
                if bt == 3:
                    oa, ob = _fb_d(lo, _fb(up, -F[i]))
                    out[i] = oa * I + ob * out[i]
        return out

    def norm(v):
        return np.sqrt(np.sum(v * v, axis=0))

    x = old[:no].copy()
    code = np.zeros(N, int)
    pts = np.arange(N)
    tolf, tolx = float(o["solver_tolf"]), float(o["solver_tolx"])
    with np.errstate(all="ignore"):
        f, ctx = residual(x, pts)
        J = jacobian(x, ctx)
        fn = norm(f)
        bad = np.isnan(f).any(0) | np.isnan(J).any((0, 1))
        code[(fn < tolf) & ~bad] = -1
        go = ~bad & ~(fn < tolf)
        live, f, J, fn = pts[go], f[:, go], J[:, :, go], fn[go]
        m = len(live)
        dg, delta, succ, slow, it = None, np.zeros(m), np.zeros(m, int), np.zeros(m, int), 1
        X = x[:, live]
        while len(live):
            m = len(live)
            jcn = np.sqrt((J * J).sum(0))
            dg = np.where(jcn != 0, jcn, 1.0) if it == 1 else np.maximum(0.1 * dg, jcn)
            xnorm = norm(dg * X)
            if it == 1:
                delta = np.where(xnorm > 0, xnorm, 1.0) * float(o["solver_factor"])
            Jm = np.moveaxis(J, 2, 0)
            try:
                gn = np.linalg.solve(Jm, f.T[:, :, None])[:, :, 0].T
            except np.linalg.LinAlgError:
                gn = np.array([np.linalg.lstsq(Jm[k], f[:, k], rcond=None)[0] for k in range(m)]).T
            qn = norm(dg * gn)
            s = np.einsum("ijm,im->jm", J, f) / dg
            sn = norm(s)
            s = np.where(sn > 0, s / sn / dg, s)
            tn = norm(np.einsum("ijm,jm->im", J, s))
            snm = np.where(sn > 0, sn / tn ** 2, 0.0)
            dxn, snmd = delta / qn, snm / delta
            tmp = fn / sn * (fn / qn) * snmd
            al = dxn * (1 - snmd ** 2) / (tmp - dxn * snmd ** 2 + np.sqrt((tmp - dxn) ** 2 + (1 - dxn ** 2) * (1 - snmd ** 2)))
            al = np.where(sn > 0, np.where(snm < delta, al, 0.0), dxn)
            p = -np.where(qn <= delta, gn, al * gn + (1 - al) * np.minimum(snm, delta) * s)
            pnorm = norm(dg * p)
            X2 = X + p
            f2, ctx2 = residual(X2, live)
            fn2 = norm(f2)
            done = fn2 < tolf
            act = np.where(fn2 < fn, 1 - (fn2 / fn) ** 2, -1.0)
            t = norm(f + np.einsum("ijm,jm->im", J, p))
            pre = np.where(t < fn, 1 - (t / fn) ** 2, 0.0)
            ratio = np.where(pre > 0, act / pre, 0.0)
            if it == 1:
                delta = np.fmin(delta, pnorm)
            fail = ratio < 0.1
            succ = np.where(fail, 0, succ + 1)
            delta = np.where(fail, delta / 2, np.where(np.abs(1 - ratio) <= 0.1, 2 * pnorm,
                                                       np.where((ratio >= 0.5) | (succ > 1), np.maximum(delta, 2 * pnorm), delta)))
            move = (ratio >= 1e-4) & ~done
            skip = np.zeros(m, bool)
            if move.any():
                J2 = jacobian(X2, ctx2)
                skip = move & (np.isnan(f2).any(0) | np.isnan(J2).any((0, 1)))
                ok = move & ~skip
                X, f, fn = np.where(ok, X2, X), np.where(ok, f2, f), np.where(ok, fn2, fn)
                J = np.where(ok, J2, J)
                xnorm = np.where(ok, norm(dg * X), xnorm)
                delta = np.where(skip, delta / 2, delta)
            slow = np.where(~skip & (act >= 0.001), 0, slow + 1)
            it += 1
            c = np.zeros(m, int)
            c[slow == 15] = 4
            c[(tolx > 0) & (np.maximum(0.1 * delta, pnorm) <= 10 * np.finfo(float).eps * xnorm)] = 5
            c[delta <= tolx * xnorm] = 3
            c[skip] = 0
            if it == int(o["solver_max_iter"]):
                c[~skip] = 2
            elif it > max(int(o["solver_max_iter"]), 1000) + 100:
                c[:] = 2
            c[done] = 1
            X = np.where(done, X2, X)
            end = c != 0
            code[live[end]] = c[end]
            x[:, live[end]] = X[:, end]
            k = ~end
            live, X, f, J, fn, dg, delta, succ, slow = live[k], X[:, k], f[:, k], J[:, :, k], fn[k], dg[:, k], delta[k], succ[k], slow[k]
        # the auxiliary variables of the solution
        _, (_, _, reg) = residual(x, pts)
        new = np.zeros((nh, N), order="F")
        new[:no] = x
        for t, pos in P.aux:
            t.run_numpy(reg)
            for q, i in zip(t.out, pos):
                reg[r_yh + i] = new[i - nh] = np.broadcast_to(reg[q], (N,))
    bad = np.flatnonzero((code != 1) & (code != -1))
    if stop and len(bad):
        return new, int(bad[0]) + 1, int(code[bad[0]])
    return new, 0, 0


# ---------------------------------------------------------------------------------------------- the solver
_REASONS = {0: "Nonlinear system ill-behaved at the initial guess", 2: "Maximum number of iterations reached",
            3: "Spurious convergence (trust region radius too small)", 4: "Iteration not making good progress",
            5: "Tolerance too small, no further improvement possible"}


class Solver:
    """compute_steady_state_tensor: the state that persists between the evaluations of the calibration."""

    def __init__(self, H, A, lb, ub, opt, target, free, out, tags):
        self.H, self.A, self.opt, self.out, self.tags = H, A, opt, out, tags
        self.target, self.free = target, free
        self.params, self.y = H.params.copy(), A["y"].copy()
        self.house = Household(H, A, lb, ub, opt["time_iteration"])
        self.old = A["x_bar"].copy(order="F")
        self.old[H.mult] = 0.0
        self.ti = dict(converged=False, iterations=0, residual_norm=0.0, policies=None)
        self.dist = dict(converged=False, iterations=0, residual_norm=0.0, hist=None)
        self.Ix, self.residuals = np.zeros(H.nh), np.zeros(0)
        self.on_grid = K.corners(A["on_policy_ind"], A["on_policy_w"], A["pol_dims"])
        self.p, ok = K.stationary(A["Mu"], float(opt["forward"]["tol"]), int(opt["forward"]["max_iter"]))
        if not ok:
            raise MatlabError("compute_steady_state_tensor: Stationary distribution of heterogeneous shocks: convergence failed!")

    def say(self, level, text):
        if self.out is not None and level:
            self.out(text.rstrip() + "\n")

    # ------------------------------------------------------------------ solve_time_iteration_tensor
    def time_iteration(self):
        H, o, ti = self.H, self.opt["time_iteration"], self.ti
        v = int(o["verbosity"]) == 2
        lr, tol, early = float(o["learning_rate"]), float(o["tol"]), int(o["early_stopping"])
        self.house.prepare(self.y, self.params)
        self.say(v, "  === Time Iteration ===")
        prev, rises, old, diff, new = np.finfo(float).max, 0, self.old, 0.0, None

        def store(ok, it):
            ti.update(converged=ok, iterations=it, residual_norm=diff)
        ended = False
        for it in range(1, int(o["max_iter"]) + 1):
            new, at, code = self.house.sweep(old, bool(o["solver_stop_on_error"]))
            if at:
                self._point(new, old, at - 1, code)
                raise MatlabError("compute_steady_state_tensor: Time iteration failed: Household solver did not converge")
            d = np.abs(new - old)
            diff = float(np.nanmax(d)) if not np.isnan(d).all() else np.nan
            self.say(v, f"  Iter {it:4d}: ||Δpolicy|| = {_es(diff, 12, 4)}, tol = {_es(tol, 12, 4)}")
            rises = rises + 1 if diff > prev else 0
            prev = diff
            if early > 0 and rises >= early:
                self.say(v, f"  Early stopping: {rises:3d} consecutive increases in ||Δpolicy||")
                store(False, it)
                old, ended = new, True
                break
            if diff < tol:
                self.say(v, f"  Converged in {it:4d} iterations")
                store(True, it)
                old, ended = new, True
                break
            old = np.asfortranarray(lr * new + (1.0 - lr) * old)
        if not ti["converged"]:
            self.say(v, "    Warning: Time iteration did not converge")
            if ti["iterations"] == 0:
                ti.update(iterations=int(o["max_iter"]), residual_norm=diff)
                old = new if new is not None else old
        self.ended = ended and ti["converged"]
        old = np.array(old, order="F")
        for i in range(H.n_orig):                                                    # a binding bound holds exactly
            if self.house.btype[i] in (1, 3):
                old[i, old[i] - self.house.lb[i] < np.sqrt(1e-14)] = self.house.lb[i]
            if self.house.btype[i] in (2, 3):
                old[i, self.house.ub[i] - old[i] < np.sqrt(1e-14)] = self.house.ub[i]
        self.old = ti["policies"] = old

    def _point(self, x, old, j, code):
        """What Dynare prints about the point where solver_stop_on_error stops."""
        H, A = self.H, self.A
        say = self.out or (lambda t: None)
        sm, no = A["sm"], H.n_orig
        t = [f"    Trust region failed at grid point (j_e={j % A['Ne'] + 1}, j_a={j // A['Ne'] + 1})", f"    Reason: {_REASONS.get(code, '')}",
             "    Initial guess (x_orig):"]
        t += [f"      x({i + 1}) = {_es(x[i, j], 15, 6)}" for i in range(no)] + ["    Grid point states:"]
        t += [f"      state({i + 1}) = {_es(sm[H.nx + i, j], 15, 6)}" for i in range(len(H.states))] + ["    Shocks:"]
        t += [f"      shock({i + 1}) = {_es(sm[i, j], 15, 6)}" for i in range(H.nx)] + ["    Bounds:"]
        t += [f"      var {i + 1}: [{_es(self.house.lb[i], 12, 4)}, {_es(self.house.ub[i], 12, 4)}], type={self.house.btype[i]}" for i in range(no)]
        t += ["    Evaluating residuals at failed point...", "    Full residuals (before extraction):"]
        Ne, nh = A["Ne"], H.nh
        yh = np.zeros((3 * nh, 1), order="F")
        yh[H.state_var, 0], yh[nh:nh + no, 0] = sm[H.nx:, j], x[:no, j]
        xh = np.asfortranarray(sm[:H.nx, j:j + 1])
        aux = H.equations.het_aux[0] if H.set_auxiliary and H.equations.het_aux else {}
        for i, r in aux.items():
            yh[i - 1] = H._het([r], self.y, A["x"], yh, xh, self.params, self.y)
        yh[[nh + i for i in H.mult]] = 0.0
        at = [K.bracket(g, x[k, j:j + 1]) for g, k in zip(A["pgrid"], H.state_var)]
        idx, beta = K.corners(np.array([a[0] for a in at]).T, np.array([a[1] for a in at]).T, A["pol_dims"])
        V = old.reshape(nh, Ne, -1, order="F")
        for i, b in zip(idx, beta):
            if i >= 0:
                yh[2 * nh:, 0] += b * (V[:, :, i] @ A["Mu"][j % Ne])
        R = H.equations.het_resid
        res = H._het([R[i] for i in sorted(R)], self.y, A["x"], yh, xh, self.params, self.y)[:, 0]
        t += [f"      resid({i + 1}) = {_es(v, 15, 6)}" for i, v in enumerate(res)]
        say("\n".join(t) + "\n")

    # ------------------------------------------------------------------ solve_distribution_tensor and the aggregates
    def distribution(self):
        H, A, o = self.H, self.A, self.opt["forward"]
        nh, Ne, N = H.nh, A["Ne"], A["Nom"]
        verb = int(o["verbosity"])
        V = self.old.reshape(nh * Ne, -1, order="F")
        pol = self.policies = K.interpolate(*self.on_grid, V, N // Ne).reshape(nh, N, order="F")
        ns = len(H.states)
        ind, w = np.empty((N, ns), np.int32, order="F"), np.empty((N, ns), order="F")
        for k in range(ns):
            ind[:, k], w[:, k] = K.bracket(A["dgrid"][k], pol[H.state_var[k]])
        idx, beta = K.corners(ind, w, A["d_dims"])
        ratio = K.ratios(w)
        Na, every, most, tol = N // Ne, int(o["check_every"]), int(o["max_iter"]), float(o["tol"])
        if every < 1:
            raise MatlabError("forward_check_every must be positive")
        d = np.tile(self.p / Na, Na)
        self.say(verb == 2, "  === Forward Iteration ===")
        it, ok, diff = 0, False, 0.0
        while it < most and not ok:
            k = min(every - it % every, most - it)
            diff = K.forward(idx, beta, ratio, A["Mu"], k, d)
            it += k
            self.say(verb == 2, f"  Forward iter {it:6d}: ||ΔD|| = {_es(diff, 10, 3)}, tol = {_es(tol, 10, 3)}")
            ok = diff < tol
        if ok:
            self.say(verb == 2, f"  Distribution converged in {it} iterations (norm: {_es(diff, 10, 3)})")
        else:
            self.say(verb >= 1, f"    WARNING: Distribution did not converge after {most} iterations (norm: {_es(diff, 10, 3)})")
        self.dist.update(converged=ok, iterations=it if ok else most, residual_norm=diff, hist=d)
        return ok

    def evaluate(self):
        """agg_resid_tensor: False where the distribution did not converge."""
        H, A, verb = self.H, self.A, int(self.opt["calibration"]["verbosity"]) == 2
        self.time_iteration()
        ok = self.distribution()
        self.say(verb, "  === Aggregate variables and residuals ===")
        from ..refblas import gemv_n
        self.Ix = gemv_n(self.policies, self.dist["hist"])
        yagg = np.zeros(0)
        if H.n_Ix:
            yagg = self.Ix[[a[2] - 1 for a in H.aggregates]]
            self.y[H.n_agg + np.array([e - 1 for t, e in H.aux_vars if t == 14], int)] = yagg
        if H.n_agg > 0:
            t = H.equations.agg.tape([H.equations.agg_resid[i] for i in sorted(H.equations.agg_resid)])
            self.residuals = t.run(t.registers(y=self.y, x=A["x"], params=self.params, steady_state=self.y, yagg=yagg))[:, 0]
        if verb:
            self.say(1, "  Aggregate residuals:")
            for i in range(H.n_agg_orig):
                self.say(1, f"    {self.tags.get(i + 1, str(i + 1))}: {_es(self.residuals[i], 15, 6)}")
            most = np.nanmax(np.abs(self.residuals)) if H.n_agg else -np.finfo(float).max
            self.say(1, f"  Max norm: {_es(most, 15, 6)}, tol = {_es(float(self.opt['calibration']['tolf']), 15, 6)}")
            if len(self.free):
                self.say(1, "  Calibration iteration complete")
        return ok

    # ------------------------------------------------------------------ calibration.f08
    def calibrate(self, names, x0, bounds):
        o = self.opt["calibration"]
        verb = int(o["verbosity"]) == 2
        if not len(self.free):
            ok = self.evaluate()
            norm = float(np.nanmax(np.abs(self.residuals))) if len(self.residuals) else -np.finfo(float).max
            self.say(verb, "No calibration parameters - computing residuals only")
            return dict(converged=ok, iterations=1, residual_norm=norm, params=None)
        self.say(verb, "=== Parameter Calibration (Broyden) ===")
        self.say(verb, "  Initial parameter guesses:")
        for i, n in enumerate(names):
            self.say(verb, f"    {n} = {_es(x0[i], 12, 5)} (lb={_es(bounds[0, i], 12, 5)}, ub={_es(bounds[1, i], 12, 5)})")

        def fcn(x):
            self.params[self.free] = x
            ok = self.evaluate()
            if not ok:
                return None
            f = self.residuals[self.target - 1].copy()
            for n, i in zip(names, self.free):
                self.say(verb, f"  {n} = {_es(self.params[i], 12, 5)}")
            return f
        x, f, info, nfev = broyden(fcn, x0, float(o["tolf"]), int(o["max_iter"]), bounds, self.say if verb else None)
        self.say(verb, "Calibration converged successfully!" if info == 0 else "Calibration failed to converge")
        if info:
            self.say(verb, "    Broyden: " + ("", "Maximum iterations exceeded", "Singular Jacobian encountered", "Too many backtracks",
                                              "Function evaluation error")[info])
        elif verb:
            self.say(1, "Calibrated parameters:")
            for n, v in zip(names, x):
                self.say(1, f"  {n} = {_es(v, 12, 5)}")
            self.say(1, f"Converged in {nfev:4d} function evaluations")
        self.say(verb, "Calibration complete")
        return dict(converged=info == 0, iterations=nfev, residual_norm=float(np.nanmax(np.abs(f))), params=x)


def _solve(J, b):
    """dgesv, or None for a singular matrix"""
    if _rl.exact():
        LU, ip, info = _rl._getrf(J)
        return None if info else np.asarray(_rl.getrs(LU, ip, b.reshape(-1, 1)), float).ravel()
    try:
        return np.linalg.solve(J, b)
    except np.linalg.LinAlgError:
        return None


def broyden(fcn, x0, tol, max_iter, bounds, say=None):
    """broyden_solver.f08: ``(x, f, info, evaluations)``; info 0 success, 1 too many iterations, 2 singular Jacobian, 3 too many
    backtracks, 4 the function failed."""
    from ..refblas import ddot, gemv_n
    n, x, h = len(x0), np.array(x0, float), 1e-5
    f = fcn(x)
    nfev = 1
    if f is None:
        return x, np.zeros(n), 4, nfev
    J = np.empty((n, n), order="F")
    for it in range(1, max_iter + 1):
        if np.nanmax(np.abs(f)) < tol:
            return x, f, 0, nfev
        if it == 1:
            if say:
                say(1, "  Computing initial Jacobian via finite differences...")
            for i in range(n):
                xp = x.copy()
                xp[i] = x[i] + h
                fp = fcn(xp)
                nfev += 1
                if fp is None:
                    return x, f, 4, nfev
                J[:, i] = (fp - f) / h
                if say:
                    say(1, f"    FD[{i + 1:2d}]: x={_es(x[i], 12, 5)}, h={_es(h, 12, 5)}, f={_es(f[0], 12, 5)}, f_pert={_es(fp[0], 12, 5)}")
                    say(1, f"           J={_es(J[0, i], 12, 5)}")
        dx = _solve(J, -f)
        if dx is None:
            return x, f, 2, nfev
        for _ in range(30):
            xn = x + dx
            for i in range(n):
                if np.isfinite(bounds[0, i]):
                    xn[i] = max(xn[i], bounds[0, i])
                if np.isfinite(bounds[1, i]):
                    xn[i] = min(xn[i], bounds[1, i])
            fn = fcn(xn)
            nfev += 1
            if fn is not None:
                break
            dx = dx * 0.5
        else:
            return x, f, 3, nfev
        df, dx = fn - f, xn - x
        f, x = fn, xn
        q = ddot(dx, dx)
        if q >= 1e-30:
            v = (df - gemv_n(J, dx)) * (1.0 / q)
            J += v[:, None] * dx[None, :]
    return x, f, 1, nfev


# ---------------------------------------------------------------------------------------------- compute_steady_state.m
def _targets(H, given):
    """indices.target_equations: the equations the user names, or those with a SUM."""
    if given:
        out = []
        for e in given:
            if isinstance(e, str):
                at = [i for i, t in sorted(H.tags.items()) if t == e]
                if not at:
                    raise MatlabError(f"Equation name '{e}' not found in M_.equations_tags.")
                if at[0] > H.n_agg_orig:
                    raise MatlabError(f"Equation '{e}' (index {at[0]}) is not an aggregate equation (must be <= {H.n_agg_orig}).")
                out.append(at[0])
            elif is_num(e) and np.size(e) == 1:
                k = float(np.ravel(e)[0])
                if k < 1 or k > H.n_agg_orig:
                    raise MatlabError(f"Invalid calibration target equation index {k:g}. Must be between 1 and {H.n_agg_orig}.")
                out.append(int(k))
            else:
                raise MatlabError("Calibration target equation must be a number or string, got cell.")
        return np.unique(np.array(out, int)), "user-specified"
    cols = [H.n_agg + e for t, e in H.aux_vars if t == 14]
    rows = H.agg_row[np.isin(H.agg_col, cols)]
    return np.unique(rows[rows <= H.n_agg_orig]).astype(int), "auto-detected (SUM operators)"


def compute(H, opt, given, warn, out):
    """``[oo_het, M_params] = compute_steady_state(M_, options_het, oo_het, steady_state)``: ``(fields, arrays, parameters)``."""
    from ..matlab import _sprintf

    def fmt(f, *a):
        return _sprintf(f, [_F(v) if isinstance(v, (int, float)) else v for v in a])
    fields, A = load(H, opt, given, True, warn)
    ss, sizes = fields["steady_state"], fields["sizes"]
    lb, ub = H.complementarity()
    free = ss.get("free_parameters")
    if free is None:
        free = Struct()
    keys = list(free) if isinstance(free, Struct) else []
    ind = [i for i, n in enumerate(H.param_names) if n in keys]
    names = [H.param_names[i] for i in ind]
    if len(names) != len(keys):
        # the message of the m-file indexes the names it found with a mask over the fields of free_parameters
        raise MatlabError("Misspecified steady-state input `steady_state.free_parameters`. The following parameters are missing in "
                          f"`M_.param_names`: {' '.join(k for k in keys if k not in H.param_names)}.")
    n = len(names)
    bounds, x0 = np.array([[-np.inf] * n, [np.inf] * n]).reshape(2, n), np.full(n, np.nan)
    for i, p in enumerate(names):
        q = free[p]
        if not (isinstance(q, Struct) and "initial_guess" in q):
            raise MatlabError("Misspecified steady-state input `steady_state`: the `steady_state.free_parameters."
                              f"{p}.initial_guess` field is missing.")
        x0[i] = float(np.ravel(q["initial_guess"])[0])
        for k, b in enumerate(("lower_bound", "upper_bound")):
            if b in q:
                bounds[k, i] = float(np.ravel(q[b])[0])
        if np.isfinite(bounds[:, i]).all() and bounds[0, i] > bounds[1, i]:
            raise MatlabError(f"Misspecified steady-state input: incompatible values for `steady_state.free_parameters.{p}.lower_bound` and "
                              f"`steady_state.free_parameters.{p}.upper_bound`.")
    cal, ti = opt["calibration"], opt["time_iteration"]
    t = cal["target_equations"]
    target, source = _targets(H, list(t.items) if isinstance(t, Cell) else [t] if isinstance(t, str) and t else
                              [_F(v) for v in np.ravel(t)] if is_num(t) else [])
    if n > 0 and len(target) != n:
        raise MatlabError(f"Number of calibration target equations ({len(target)}) must match number of unknown parameters ({n}).\n"
                          f"Target equations: [{', '.join(map(str, target))}]\nUnknown parameters: [{', '.join(names)}]")
    if n > 0 and float(cal["tolf"]) < float(ti["tol"]):
        warn(fmt("Calibration tolerance (calibration_tolf=%.2e) is smaller than time iteration tolerance (time_iteration_tol=%.2e).\nThe calibration "
                 "step may attempt to match noise in the inner solver. Consider increasing calibration_tolf or decreasing time_iteration_tol.",
                 float(cal["tolf"]), float(ti["tol"])))
    verb = int(cal["verbosity"])

    def label(i):
        return f" ({H.tags[i]})" if i in H.tags else ""
    if verb == 1 and n > 0:
        out("\n=== Calibration Target Equations ===\n" + "".join(f"  Equation {i:3d}{label(i)}\n" for i in target) + f"Source: {source}\n\n")
    S = Solver(H, A, lb, ub, opt, target, np.array(ind, int), out, H.tags)
    r = S.calibrate(names, x0, bounds)
    H.last_solver = dict(r, time_iteration=S.ti, distribution=S.dist, Ix=S.Ix, residuals=S.residuals)
    yes = {True: "true", False: "false"}
    if r["converged"] and not S.ended and not dynare_bug("het-time-iteration-unconverged",
                                                        getattr(H.model, "_replicate_dynare_bugs", False), H.model):
        raise MatlabError(fmt("Steady-state computation failed: the policy functions of the time iteration have not converged (residual "
                              "%.3e after %d iterations, tolerance %.3e). Increase time_iteration_max_iter or change the other "
                              "time_iteration options. (Dynare 7.2 accepts such policies without a word.)", S.ti["residual_norm"],
                              S.ti["iterations"], float(ti["tol"])))
    if not r["converged"]:
        raise MatlabError(fmt("Steady-state computation failed to converge after %d iterations.\nFinal residual norm: %.6e\nTime iteration: %s "
                              "(iter=%d, resid=%.3e)\nDistribution: %s (iter=%d, resid=%.3e)", r["iterations"], r["residual_norm"],
                              yes[S.ti["converged"]], S.ti["iterations"], S.ti["residual_norm"], yes[S.dist["converged"]],
                              S.dist["iterations"], S.dist["residual_norm"]))
    if n > 0:
        H.params = H.params.copy()
        H.params[ind] = r["params"]
        if verb >= 1:
            out("\n=== Calibrated Parameters ===\n" + "".join(fmt("  %-20s = %12.6f\n", p, v) for p, v in zip(names, r["params"])) + "\n")
    shape = [int(sizes["shocks"][s]) for s in H.shocks]
    pshape, dshape = shape + [int(v) for v in A["pol_dims"]], shape + [int(v) for v in A["d_dims"]]
    ss = ss.clone()
    ss["pol"] = ss["pol"].clone()
    val = ss["pol"]["values"] = ss["pol"]["values"].clone()
    for i in range(H.n_orig):
        val[H.names[i]] = ret(S.old[i].reshape(pshape, order="F").copy(order="F"))
    ss["d"] = ss["d"].clone()
    ss["d"]["hist"] = ret(S.dist["hist"].reshape(dshape, order="F"))
    if "free_parameters" not in ss:
        ss["free_parameters"] = Struct()
    if verb == 1:
        if n > 0:
            out(fmt("\n=== Steady-State Convergence ===\nOverall: %s after %d calibration iterations\nTarget equations residual norm: %.6e\n\n",
                    yes[r["converged"]], r["iterations"], r["residual_norm"]))
        else:
            out(fmt("\n=== Heterogeneous Block Computation ===\nAggregate residual norm: %.6e\n\n", r["residual_norm"]))
        for head, d, what in (("Time Iteration (Backward)", S.ti, "sup"), ("Distribution (Forward)", S.dist, "L1")):
            out(fmt("%s:\n  Converged: %s\n  Iterations: %d\n  Residual norm (%s): %.6e\n\n", head, yes[d["converged"]], d["iterations"], what,
                    d["residual_norm"]))
    if n > 0 and r["residual_norm"] > float(cal["tolf"]):
        raise MatlabError(fmt("Target equations residual (%.6e) exceeds tolerance (%.6e).\nSteady state may not be accurate.", r["residual_norm"],
                              float(cal["tolf"])))
    if verb == 1:
        out("=== Aggregate Equation Residuals ===\n" + "".join(
            fmt("  Equation %3d%s: %12.6e\n", int(i), label(int(i)), float(S.residuals[i - 1]))
            for i in (target if n > 0 else range(1, len(S.residuals) + 1))) + "\n")
    opt = dict(opt, check=dict(opt["check"], tolf=np.inf))
    fields, A = load(H, opt, ss, False, warn, out)
    if H.n_agg_orig > 0:
        G = A["G"]
        refuse_nan(H, G, "heterogeneity_compute_steady_state")
        if not np.isnan(G).any() and np.max(np.abs(G)) > float(cal["tolf"]):
            raise MatlabError("heterogeneity_compute_steady_state: residuals too large on aggregate equations. This likely means that you did not "
                              "give the right value for aggregate endogenous variables (they are not recomputed by this command). Alternatively, if "
                              "you want to go ahead with those values, you can increase the value of the \"calibration_tolf\" option.")
    return fields, A, H.params
