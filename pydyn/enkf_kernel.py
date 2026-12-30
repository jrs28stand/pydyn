# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""``enkf.enkf_filter`` compiled (``_ckernels/obc.c``, last section) for :class:`pydyn.enkf.EngineTransition` at orders 1 and 2.

The method, the draws, the tolerances and the order of the solver's guesses are those of the Python code, which stays as definition and
fall-back; the sums are taken in another order (default mode only: ``PYDYN_REGROUP=0`` or ``PYDYN_OBC_KERNEL=0`` run the Python code).  What is saved:
only the rows that the next period, the solver and the data need are carried; one pass over the draws instead of two singular value
decompositions; the residuals of the wedge equations only where a guess has a wedge."""
from __future__ import annotations

import ctypes

import numpy as np

from . import obc_kernel as _ok

_i, _d, _vp = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
_INTS = ("N", "T", "p", "ns", "nx", "nt", "order", "nq", "ngt", "nxx", "nws", "nc", "nb", "len", "orth", "n", "dim", "npc", "manyq")
_IN = ("Z", "rootQ", "H", "Y", "B", "Qd", "c2", "Fs", "qa", "qb", "gt", "xa", "xb", "G", "Gt", "q0", "Gf", "q0f", "V0t", "jb", "row0")
_OUT = ("s", "x1", "U", "Uz", "lik", "share", "stats", "open", "wopen", "fopen", "failed", "flags")
_COUNT = ("nopen", "t", "phase", "spare", "where")
_ALL = ("X", "ghx", "ghu", "Qf", "c2f", "P", "V0", "ist", "ov", "pc", "predicted", "filtered", "prior", "post", "shp", "shs")


class _Filter(ctypes.Structure):
    _fields_ = [(k, _i) for k in _INTS] + [(k, _vp) for k in _IN + _OUT] + [(k, _i) for k in _COUNT] + [("info", _d)] + [(k, _vp) for k in _ALL + ("work",)]


_ready = [False]


def library():
    L = _ok.library()
    if L is not None and not _ready[0]:
        for f in (L.pydyn_enkf_run, L.pydyn_enkf_step):
            f.restype, f.argtypes = _i, [_vp, _vp]
        L.pydyn_enkf_project.restype = _i
        L.pydyn_enkf_project.argtypes = [_i] * 3 + [_vp] * 2
        L.pydyn_enkf_burnin.restype = None
        L.pydyn_enkf_burnin.argtypes = [_i] * 6 + [_vp] * 11
        L.pydyn_enkf_free.restype = None
        L.pydyn_enkf_free.argtypes = [_vp]
        _ready[0] = True
    return L


def _dbl(x):
    return np.ascontiguousarray(x, float)


def quadratic(ghxx_folded, ghxu, ghuu, iu, ju):
    """``(Q, a, b)``: half the sum of the second-order terms is Q times the products of the rows a and b of [states; shocks]; only products that occur."""
    n, _ = ghxx_folded.shape
    nx = int(round(np.sqrt(ghuu.shape[1])))
    ns = ghxu.shape[1] // nx
    i, j = np.triu_indices(nx)
    uu = ghuu.reshape(n, nx, nx)
    uu = (uu[:, i, j] + uu[:, j, i]) * np.where(i == j, 0.5, 1.0)
    Q = np.hstack([0.5 * ghxx_folded, 0.5 * uu, ghxu])
    a = np.concatenate([iu, ns + i, np.repeat(np.arange(ns), nx)])
    b = np.concatenate([ju, ns + j, np.tile(ns + np.arange(nx), ns)])
    keep = np.flatnonzero((Q != 0).any(axis=0))
    return _dbl(Q[:, keep]), a[keep], b[keep]


def burnin(tr, x1, x2, root, draws, periods):
    """``periods`` periods of ``enkf.SecondOrderTransition``'s recursion on the state variables: the new (x1, x2), or None."""
    L, (ns, N), nx = library(), x1.shape, tr.n_exo
    if L is None or not ns or not nx:
        return None
    i = tr.ist
    Q, a, b = quadratic(tr._ghxx[i], tr.ghxu[i], tr.ghuu[i], tr._iu, tr._ju)
    rows = np.flatnonzero((Q != 0).any(axis=1))
    z = [_dbl(draws.burnin(t, nx)) for t in range(periods)]
    at = (_vp * periods)(*[x.ctypes.data for x in z])
    x1, x2 = np.array(x1, float, order="C"), np.array(x2, float, order="C")
    m = [_dbl(np.hstack([tr.ghx[i], tr.ghu[i]])), _dbl(tr.ghx[i]), _dbl(Q[rows]), _dbl(0.5 * tr.ghs2[i])]
    m += [np.ascontiguousarray(v, np.int32) for v in (rows, a, b)] + [_dbl(root)]
    L.pydyn_enkf_burnin(N, periods, ns, nx, a.size, rows.size, *[v.ctypes.data for v in m], at, x1.ctypes.data, x2.ctypes.data)
    return x1, x2


#: how far the two solutions of the model may differ (they come from different factorisations): in standard deviations, see ``_apart``
SAME = 1e-6


def _apart(D, A, sd):
    """The largest entry of the difference ``D`` of two versions of the matrix ``A``, free of the units of the variables: every column is multiplied by the
    standard deviation of its variable, and every row is relative to its largest entry, or to that of the median row where this is
    larger (rows that are zero but for rounding)."""
    D, A = np.abs(D) * sd, np.abs(A) * sd
    row = A.max(axis=1, initial=0.0)
    some = row[row > 0]
    return float((D.max(axis=1, initial=0.0) / np.maximum(row, float(np.median(some)) if some.size else 1e-300)).max(initial=0.0))


class Rules:
    """The matrices of one transition: the total before the period's news shocks is ``B [s; u] + Qd z2 + c2`` for the variables ``rows`` (the state
    variables first, then ``obs``), with ``s`` the state variables of the total and z2 products of the first-order states and the shocks."""

    def __init__(self, trans, obs):
        h, n = trans.h, trans.n
        ns, nx = len(h.ist), trans.n_exo
        self.solver = _ok.regime(h.rb) if h.news is None else _ok.lcp(h.news.Mo, h.nws, h.news._mscale, h._fac_cache)
        self.ok, self.why = False, ""
        if self.solver is None:
            self.why = "the compiled solver of the constraints is not available for this model" + _ok.why_not(h)
            return
        if not ns or not nx:
            self.why = "the model has no state variables or no shocks"
            return
        ov, sv = np.asarray(h.ov, int), np.asarray(h.ov, int)[h.ist]
        G, q0, row0, aC, aJ = _ok._inputs(h)
        Gy, Gx, Go = G[:, :n], G[:, n:G.shape[1] - n], G[:, G.shape[1] - n:]
        # the paths of the model and of the effects of past news shocks follow the same rule, so the solver needs their sum only
        P = h.ob.P
        rest = np.ones(n, bool)
        rest[sv] = False
        if np.any(P[:, rest]) or np.any(aC[:, rest]):
            self.why = "variables that are not states have an effect on the next period"
            return
        # that the two solutions of the model (h.ghx, and P with its inputs G) are the same one: compared in standard deviations, so
        # that a variable in small units (coefficients of 1e5 and more, with rounding errors in proportion) does not decide
        S = trans.P0s
        sds = np.sqrt(np.maximum(np.diag(S), 0.0))
        sd = np.empty(n)
        sd[ov] = np.sqrt(np.maximum(((h.ghx @ S) * h.ghx).sum(axis=1) + ((h.ghu @ h.Sigma) * h.ghu).sum(axis=1), 0.0))
        apart = max(_apart(h.ghx - P[np.ix_(ov, sv)], h.ghx, sds), _apart(Gy - Go[:, ov], np.maximum(np.abs(Gy), np.abs(Go[:, ov])), sd[ov]))
        if not apart <= SAME:
            self.why = f"the two solutions of the model that it needs differ by {apart:.0e} of a standard deviation"
            return
        self.ok = True
        inv = np.empty(n, int)
        inv[ov] = np.arange(n)
        used = ov[np.flatnonzero((Gy != 0).any(axis=0))]
        rows = np.concatenate([sv, np.asarray(obs, int)])
        rows = np.concatenate([rows, np.setdiff1d(used, rows)])
        at = {int(v): i for i, v in reversed(list(enumerate(rows)))}
        gt = np.array([at[int(v)] for v in used], int)
        two = h.order == 2
        xx = np.flatnonzero((Gx != 0).any(axis=0)) if two else np.zeros(0, int)
        tail = np.zeros((G.shape[0], ns + nx))
        tail[row0] = np.hstack([aC[:, sv], aJ])
        self.G = _dbl(np.hstack([Gy[:, inv[used]], Gx[:, xx], tail]))
        Gt = _dbl(self.G.T)
        r = inv[rows]
        B = _dbl(np.hstack([h.ghx[r], h.ghu[r]]))
        V0 = _dbl(trans.eng.V0.T)
        if two:
            Q, a, b = quadratic(h.ghxx_s, h.ghxu, h.ghuu, h._iu, h._ju)
            c2 = _dbl(0.5 * h.ghs2)
        else:
            Q, a, b, c2 = np.zeros((n, 0)), np.zeros(0, int), np.zeros(0, int), np.zeros(n)
        nb = len(h.rb.cols) if h.news is None else h.n_c
        jb = np.asarray(h.rb._jb) if h.news is None else np.arange(h.n_c)
        pc = np.flatnonzero((P != 0).any(axis=0))
        self.dims = dict(ns=ns, nx=nx, nt=rows.size, order=h.order, nq=a.size, ngt=gt.size, nxx=xx.size, nws=h.nws, nc=h.n_c, nb=nb, len=h.T, n=n, npc=pc.size)
        # (no conditions on more than 32 blocks)
        self.ok = nb <= 32
        if not self.ok:
            self.why = f"{nb} blocks of switched equations; the limit is 32"
        i32 = lambda x: np.ascontiguousarray(x, np.int32)                                       # noqa: E731
        self.maps = dict(B=B, Qd=_dbl(Q[r]), c2=_dbl(c2[r]), Fs=_dbl(np.hstack([h.ghxs, h.ghus])), qa=i32(a), qb=i32(b), gt=i32(gt),
                         xa=i32(h._iu[xx] if two else xx), xb=i32(h._ju[xx] if two else xx), G=self.G, Gt=Gt, q0=_dbl(q0), V0t=_dbl(V0[:, rows]), jb=i32(jb), row0=i32(row0))
        fun = self.solver.functions
        self.maps["Gf"] = self.maps["q0f"] = None
        if fun is not None and len(fun[1]) <= len(h.rb._cv):                                     # affine conditions: their own rows
            rowsG = self.G[h.nws:].reshape(h.N, len(h.rb._cv), -1)
            self.maps["Gf"] = _dbl(np.einsum("fv,tvz->ftz", fun[0], rowsG).reshape(len(fun[1]) * h.N, -1).T)
            self.maps["q0f"] = _dbl((fun[1][:, None] + np.einsum("fv,tv->ft", fun[0], q0[h.nws:].reshape(h.N, -1))).ravel())
        self.full = dict(ghx=_dbl(h.ghx), ghu=_dbl(h.ghu), Qf=_dbl(Q), c2f=c2, P=_dbl(P[:, pc]), V0=V0, ist=i32(h.ist), ov=i32(ov), pc=i32(pc))
        self.sv = sv


def _stacked(draws, T, nx, p):
    """The shock draws of all periods (T, nx, N), kept with ``draws``."""
    key = ("stacked", T, nx, p)
    Z = draws._cache.get(key)
    if Z is None:
        Z = draws._cache[key] = np.ascontiguousarray(np.stack([draws.period(t, nx, p)[0] for t in range(T)]), float)
    return Z


def _complete_search(trans, d, i, beyond, error):
    """``Engine``'s complete search for member ``i`` of a period: ``(wedges, binding constraints)``, or its error; None if there is none for sure and
    the ``error`` is not asked for.  ``beyond``: the compiled iteration ended in a regime change after the horizon."""
    h, n = trans.h, trans.n
    s, u = d["s"][:, i], d["U"][:, i]
    prev = np.zeros(n)
    prev[h.ov[h.ist]] = s
    if h.order == 2:
        x1 = d["Uz"][:, i]
        y1 = h.ghx @ x1 + h.ghu @ u
        y2 = h.ghx @ (s - x1) + 0.5 * (h.ghxx_s @ (x1[h._iu] * x1[h._ju]) + h.ghuu @ np.kron(u, u) + 2 * h.ghxu @ np.kron(x1, u) + h.ghs2)
    else:
        y1, y2 = h.ghx @ s + h.ghu @ u, np.zeros(n)
    if h.news is None:
        a, Ycv, A = (np.array(x) for x in h.inputs_from_state(y1, y2, np.zeros(n), prev, u))
        if not error and h.hopeless(a, A, beyond):
            return None
        z, w, _info = h.solve_inputs(a, Ycv, A)
        return w, np.asarray(z[0], bool)
    w = h._solve(np.array(h.gap_from_state(y1, y2, np.zeros(n), prev, u)))
    return w, w.reshape(h.n_c, -1)[:, 0] > 1e-9 * max(1.0, float(np.abs(w).max()))


def _message(trans, last):
    """The text of the last member's error; ``last``: the error, or the member's state."""
    from .obc import OBCError, text_only
    if isinstance(last, tuple):
        try:
            _complete_search(trans, last[0], 0, last[1], True)
        except (OBCError, np.linalg.LinAlgError) as exc:
            last = text_only(exc)
    if isinstance(last, OBCError):
        trans.h.annotate_horizon(last)
    return str(last)


def _plain(trans):
    """Whether the transition is the one compiled here: no method replaced on the object, no cubature, order 1 or 2."""
    h, eng = trans.h, trans.eng
    return (h.order <= 2 and not h.cubature and not any(k in trans.__dict__ for k in ("_advance", "step"))
            and not any(k in eng.__dict__ for k in ("solve", "step", "_solve_regime", "_solve_lcp")))


def _rules(trans, obs):
    key = tuple(int(v) for v in obs)
    kept = trans.__dict__.setdefault("_enkf_rules", {})
    if key not in kept:
        kept[key] = Rules(trans, obs)
    return kept[key]


def _settle(trans, c, d, limit, last):
    """The complete search for the members that a period left open: those without a solution (it stops after more than ``limit``), and ``last`` or how to get
    the last error (see ``_message``)."""
    from .obc import OBCError, text_only
    bad = []
    for j in range(c.nopen):
        i = int(d["open"][j])
        beyond, d["failed"][i] = bool(d["failed"][i]), 0
        got = err = None
        try:
            got = _complete_search(trans, d, i, beyond, False)
        except (OBCError, np.linalg.LinAlgError) as exc:
            err = text_only(exc)
        if got is not None:
            d["wopen"][j], d["fopen"][j] = got
        else:
            bad.append(i)
            d["failed"][i] = 1
            if err is None:                            # not needed yet: how to get it
                last = {k: d[k][:, i:i + 1].copy() for k in ("s", "U", "Uz")}, beyond
            else:
                last = err
            if len(bad) > limit:
                break
    return bad, last


def step(trans, X, U):
    """``EngineTransition.step``: ``(X_new, failed or None, binding (N, n_c), last error)``, or None if the Python code has to run."""
    h = trans.h
    L = library()
    N = U.shape[1]
    if L is None or not _plain(trans):
        return None
    rules = _rules(trans, ())
    if not rules.ok:
        trans.declined = rules.why
        return None
    n, dim, nws, nc, ns = trans.n, trans.dim, h.nws, h.n_c, len(h.ist)
    X = np.array(X, float, order="C")
    c = _Filter(N=N, T=1, p=0, orth=0, dim=dim, **rules.dims)
    d = dict(rules.maps, **rules.full, s=X[dim - n:][rules.sv], x1=X[h.ist], U=_dbl(U), Uz=np.zeros((ns, N)), share=np.zeros((1, nc)), open=np.zeros(N, np.int32),
             fopen=np.zeros((N, nc), np.uint8), failed=np.zeros(N, np.uint8), flags=np.zeros((N, nc), np.uint8), X=X)
    for k, x in d.items():
        setattr(c, k, None if x is None else x.ctypes.data)
    ref, last = ctypes.byref(c), ""
    try:
        if L.pydyn_enkf_step(rules.solver.h, ref):
            d["wopen"] = np.zeros((c.nopen, nws))
            c.wopen = d["wopen"].ctypes.data
            bad, last = _settle(trans, c, d, trans.max_failed, last)
            if len(bad) > trans.max_failed:
                return None
            L.pydyn_enkf_step(rules.solver.h, ref)
    finally:
        L.pydyn_enkf_free(ref)
    trans.eng.counts["solves"] += N
    failed = d["failed"] != 0
    if failed.any():
        X[:, failed] = 0.0
        return X, failed, d["flags"] != 0, lambda trans: _message(trans, last)          # (kept by the transition: not to hold it)
    return X, None, d["flags"] != 0, ""


def run(trans, Y, H, rootQ, s, draws, obs, everything, store):
    """The filter: a dict of ``lik`` (T,), ``share`` (T, n_c), ``stats`` (T, 2), ``failed`` [(period, members)], ``last_error`` and, with
    ``everything``, ``predicted``, ``filtered`` (T, dim), with ``store`` also the smoother's arrays; None: the Python code has to run.  ``rootQ`` (n_exo, n_exo), or (T, n_exo, n_exo): one for each period."""
    from .enkf import EnKFError
    h = trans.h
    L = library()
    N, (p, T) = draws.N, Y.shape
    ns, nx = len(h.ist), trans.n_exo
    if L is None or not _plain(trans) or N <= ns + nx + 2 or not T or not p:
        trans.declined = _ok.off() if L is None else "cubature or a replaced method" if not _plain(trans) else \
            f"obc_enkf_members = {N} is too few for {ns} states and {nx} shocks (it takes {ns + nx + 3} or more)" if N <= ns + nx + 2 else "no data"
        return None
    rules = _rules(trans, obs)
    if not rules.ok:
        trans.declined = rules.why
        return None
    X = np.ascontiguousarray(trans.initial(draws), float)
    if not np.isfinite(X).all():
        trans.declined = "the ensemble before the first period is not finite"
        return None
    n, dim, nws, nc = trans.n, trans.dim, h.nws, h.n_c
    c = _Filter(N=N, T=T, p=p, orth=int(s["orthogonal"]), dim=dim if everything else 0, manyq=int(np.ndim(rootQ) == 3), **rules.dims)
    d = dict(rules.maps, Z=_stacked(draws, T, nx, p), rootQ=_dbl(rootQ), H=_dbl(H), Y=_dbl(Y.T), s=X[dim - n:][rules.sv], x1=X[h.ist], U=np.zeros((nx, N)),
             Uz=np.zeros((ns, N)), lik=np.zeros(T), share=np.zeros((T, nc)), stats=np.full((T, 2), np.nan), open=np.zeros(N, np.int32),
             wopen=np.zeros((N, nws)), fopen=np.zeros((N, nc), np.uint8), failed=np.zeros(N, np.uint8))
    out = {}
    if everything:
        out = dict(predicted=np.empty((T, dim)), filtered=np.empty((T, dim)))
        if store:
            out.update(initial=X.copy(), prior=np.empty((T, dim, N)), post=np.empty((T, dim, N)), shocks_prior=np.empty((T, nx, N)), shocks=np.empty((T, nx, N)))
        d.update(rules.full, X=X, predicted=out["predicted"], filtered=out["filtered"], prior=out.get("prior"), post=out.get("post"),
                 shp=out.get("shocks_prior"), shs=out.get("shocks"))
    for k, x in d.items():
        setattr(c, k, None if x is None else x.ctypes.data)
    lost, last, limit = [], "", trans.max_failed
    ref = ctypes.byref(c)
    try:
        while True:
            code = L.pydyn_enkf_run(rules.solver.h, ref)
            if code != 1:
                break
            bad, last = _settle(trans, c, d, limit, last)
            if bad:
                if len(bad) > limit:
                    raise EnKFError(f"period {c.t + 1}: the solver failed for more than {limit} of {N} members "
                                    f"(obc_enkf_max_failures = {s['max_failures']:g}); last error: {_message(trans, last)}", "solve_failure", c.t + 1)
                if len(bad) == N:
                    raise EnKFError("no member of the ensemble has a solution", "solve_failure")
                lost.append((c.t + 1, len(bad)))
        t = c.t + 1
        if code == 2:
            raise EnKFError(f"period {t}: the forecast ensemble of observable {c.where} has no spread and no measurement error (a variable pinned at its "
                            "bound, or no shock moves it): add measurement error", "singular", t)
        if code == 3:
            raise EnKFError(f"period {t}: the forecast covariance of the observables is singular (smallest eigenvalue of the correlation matrix "
                            f"{c.info:.1e}): more observables than sources of variation; add measurement error", "singular", t)
        if code == 4:
            raise EnKFError(f"period {t}: the ensemble is not finite (explosive simulation)", "not_finite", t)
        if code:
            raise np.linalg.LinAlgError(f"period {t}: no convergence")
    finally:
        L.pydyn_enkf_free(ref)
    trans.eng.counts["solves"] += N * T
    out.update(lik=d["lik"], share=d["share"], stats=d["stats"], failed=lost, last_error=(lambda: _message(trans, last)) if lost else "")
    return out
