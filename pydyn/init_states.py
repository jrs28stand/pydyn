"""Estimated initial states (``estimate_initial_states_endogenous_prior``): the routines of Dynare 7.2's estimation folder that
act on the 'init <variable>' parameters, ported statement for statement.

* ``get_pstar.m``                       -> :meth:`InitStates.get_pstar`
* ``set_init_state.m``                  -> :meth:`InitStates.set_init_state`
* ``draw_init_state_from_smoother.m``   -> :meth:`InitStates.draw`
* the initial-state branches of ``slice_sampler.m`` are in :func:`pydyn.samplers.slice_iteration` (they call this object)

All vectors over the states are in the order of ``dr.state_var`` (declaration indices in decision-rule order), which is also
the order of the 'init ' parameters in ``xparam1`` and of ``bayestopt_.mf0`` in the restricted state vector.  Only the entries
of Dynare's full-size vectors (``alphahat0``, ``state_uncertainty0``, ``a``) that are indexed through
``dr.restrict_var_list(bayestopt_.mf0)`` are ever used, so only those are kept.  In Octave mode (``reflapack.exact()``) the
matrix operations are Octave's own (dgesvd, dgemm / dgemv, LU solves); otherwise numpy's."""
from __future__ import annotations

import math

import numpy as np

from . import reflapack as _rl

__all__ = ["InitStates", "InitStateError"]


class InitStateError(Exception):
    pass


class InitStates:
    """The estimated initial states of one sampler run.

    ``est``: the :class:`~pydyn.estimation.Estimation`; ``kernel_bounds`` (``BoundsInfo``, the bounds the posterior kernel and
    ``check_bounds_and_definiteness_estimation`` use) and ``sampler_bounds`` (``sampler_options.bounds``): ``(lb, ub)`` pairs."""

    def __init__(self, est, kernel_bounds, sampler_bounds):
        o = est.options
        if o["loglinear"]:
            raise NotImplementedError("estimate_initial_states_endogenous_prior with loglinear: the sampler's initial-state "
                                      "routines are only compared with Dynare for level models")
        self.est = est
        self.mlb, self.mub = (np.asarray(kernel_bounds[0], float), np.asarray(kernel_bounds[1], float))
        self.slb, self.sub = (np.asarray(sampler_bounds[0], float), np.asarray(sampler_bounds[1], float))
        self.state_var = np.asarray(est._state_var, int)
        self.mf0 = np.asarray(est._restrict_columns, int)
        ni = len(est._groups["i"])
        self.index = np.arange(est._i_offset, est._i_offset + ni)            # index_init_state (IB), 0-based
        self.kalman_tol = float(o["kalman_tol"])
        self.eps = np.finfo(float).eps
        self.n_calls = {"pstar": 0, "set_init_state": 0, "draw": 0, "smoother": 0}

    # ------------------------------------------------------------------ pieces of Dynare's workspace
    def _svd(self, S):
        if _rl.exact():
            U, sv, _ = _rl.svd_full(S)
            return U, sv
        U, sv, _ = np.linalg.svd(S)
        return U, sv

    def _mtimes(self, A, B, ta=False):
        if _rl.exact():
            return _rl.mtimes(A, B, ta=ta)
        A = np.asarray(A, float)
        return (A.T if ta else A) @ np.asarray(B, float)

    def ys_of(self, theta):
        """``evaluate_steady_state`` at the parameters of ``theta`` (``set_all_parameters`` first)."""
        from .perturbation import BlanchardKahnError
        from .steady import steady_state
        est = self.est
        try:
            return np.asarray(est.solve(np.asarray(theta, float))[0], float)
        except BlanchardKahnError:
            return np.asarray(steady_state(est.model, est.model_params(np.asarray(theta, float)))[0], float)

    def _info(self, theta):
        """``check_bounds_and_definiteness_estimation.m``, then ``dynare_resolve(..., 'restrict')``: ``(Q, ys, T, R, info)``."""
        from .estimation import _ispd, _consistent_covariances
        from .perturbation import BlanchardKahnError
        from .steady import SteadyStateError
        est = self.est
        x = np.asarray(theta, float)
        if np.any(x < self.mlb):
            return None, None, None, None, 41
        if np.any(x > self.mub):
            return None, None, None, None, 42
        Q, Hm = est.covariances(x)
        if est._groups["cx"] and not _ispd(Q[np.ix_(est._Q_check, est._Q_check)]):
            return None, None, None, None, 43
        if (est._groups["cn"] or est._calibrated_cov_ME) and not _ispd(Hm[np.ix_(est._H_check, est._H_check)]):
            return None, None, None, None, 44
        if est._calibrated_cov_ME and not _consistent_covariances(Hm):
            return None, None, None, None, 72
        try:
            ys, G, Hs, _ = est.solve(x)
        except (SteadyStateError, BlanchardKahnError):
            return None, None, None, None, 1
        r = est._restrict
        T, R = G[np.ix_(r, r)], Hs[r, :]
        if not (np.all(np.isfinite(T)) and np.all(np.isfinite(R))):
            return None, None, None, None, 6
        return Q, np.asarray(ys, float), T, R, 0

    # ------------------------------------------------------------------ get_pstar.m (lik_init = 1)
    def get_pstar(self, theta):
        """``[Pstar, info] = get_pstar(xparam1, ...)`` with ``lik_init = 1``: the unconditional covariance of the restricted state
        vector (``lyapunov_solver``) or ``(None, info)``."""
        from . import kalman
        self.n_calls["pstar"] += 1
        Q, ys, T, R, info = self._info(theta)
        if info:
            return None, info
        try:
            return kalman.lyapunov_solver(self.est.model, T, R, Q, self.est.options), 0
        except kalman.LyapunovError as exc:
            raise InitStateError(str(exc)) from None

    # ------------------------------------------------------------------ set_init_state.m
    def set_init_state(self, xparam1, ys0):
        """``[xparam1, icheck] = set_init_state(xparam1, ys0, ...)``: projects the initial states on the null space of the
        unconditional state covariance; ``icheck`` is true only if ``xparam1`` was modified."""
        from . import kalman
        self.n_calls["set_init_state"] += 1
        x = np.array(xparam1, float)
        Q, ys, T, R, info = self._info(x)
        if info:
            return x, False                       # "error code is neither returned nor handled"
        try:
            Pstar = kalman.lyapunov_solver(self.est.model, T, R, Q, self.est.options)
        except kalman.LyapunovError as exc:
            raise InitStateError(str(exc)) from None
        mf0 = self.mf0
        P0 = Pstar[np.ix_(mf0, mf0)]
        UP, sv = self._svd(0.5 * (P0 + P0.T))
        isp = np.flatnonzero(sv > self.kalman_tol)
        dd = sv[isp]
        if dd.size == 0:
            raise InitStateError("index (_,1): out of bound; value 1 out of bound 0 (set_init_state.m: no singular value above "
                                 "kalman_tol)")
        isp = isp[:int(np.sum((dd / dd[0]) > self.eps))]
        n = len(sv)
        UPN = UP[:, len(isp):n]
        nn = UPN.shape[1]
        sv_ = self.state_var
        # a = get_init_state(zeros, ...) + dr.ys - ys0, restricted to the states (in decision-rule order)
        values = x[self.index]
        a = ((values - ys[sv_]) + ys[sv_]) - ys0[sv_]
        if nn == 0:
            return x, False
        im = np.argmax(np.abs(UPN), axis=0)
        if len(np.unique(im)) < len(im):
            # make sure we identify as many states as the null singular values
            inn = np.full(nn, np.nan)
            for k in range(nn):
                tmp = int(np.argmax(np.abs(UPN[:, k])))
                if tmp not in inn:
                    inn[k] = tmp
                else:
                    order = np.argsort(np.abs(UPN[:, k]), kind="stable")
                    offset = 0
                    while True:
                        offset += 1
                        if offset >= len(order):
                            raise InitStateError("index out of bound in set_init_state.m (no free state left)")
                        cand = int(order[len(order) - 1 - offset])
                        if cand not in inn:
                            inn[k] = cand
                            break
            im = inn.astype(int)
        check = self._mtimes(UPN, a, ta=True).ravel()
        mycheck = np.max(np.abs(check))
        if not (mycheck > self.kalman_tol):
            return x, False
        ns = len(sv_)
        rest = np.setdiff1d(np.arange(ns), im)
        a1 = a.copy()
        A = UPN[im, :].T
        rhs = self._mtimes(UPN[rest, :], a[rest], ta=True).ravel()
        if _rl.exact():
            sol = _rl.mldivide(-A, rhs)
        else:
            sol = np.linalg.solve(-A, rhs)
        a1[im] = np.ravel(sol)
        x[self.index] = a1 + ys[sv_]
        return x, True

    # ------------------------------------------------------------------ the smoother (DsgeSmoother with lik_init = 1)
    def _smoothed_initial_state(self, theta):
        """``DsgeSmoother`` with ``M_.endo_initial_state.status = false``, ``lik_init = 1``, ``smoothed_state_uncertainty``:
        ``alphahat0`` and ``state_uncertainty0``, restricted to the states.  In Octave mode, for complete data and a non-singular
        forecast-error covariance, the statements of ``missing_DiffuseKalmanSmootherH1_Z.m`` with Octave's operations
        (:meth:`_smoothed_initial_state_octave`); otherwise the smoother of :mod:`pydyn.smoother`."""
        from . import smoother
        self.n_calls["smoother"] += 1
        est = self.est
        if _rl.exact() and not est.missing:
            got = self._smoothed_initial_state_octave(np.asarray(theta, float))
            if got is not None:
                return got
        sm = smoother.smooth(est.model, estimation=est, theta=np.asarray(theta, float), lik_init=1,
                             smoothed_state_uncertainty=True, _no_init_states=True)
        a0 = np.asarray(sm.init_state, float)[self.state_var]
        V0 = np.asarray(sm.Init_State_uncertainty, float)[np.ix_(self.state_var, self.state_var)]
        return a0, V0

    def _smoothed_initial_state_octave(self, theta):
        """``DsgeSmoother.m`` (``smoother_redux``, ``lik_init = 1``, Kalman algorithm 1, no diffuse periods, no missing
        observations) up to ``alphahat0`` and ``state_uncertainty0``: the forward recursion of
        ``missing_DiffuseKalmanSmootherH1_Z.m`` (``P_t``, ``v_t``, ``F_t^{-1}``, ``L_t``) and its backward recursion for ``r_t`` and
        ``N_t``, every product as Octave's ``*``.  Returns None where Dynare switches to the univariate smoother (a singular
        ``F_t``)."""
        from . import kalman
        from .estimation import _ispd
        est = self.est
        o = est.options
        if int(o["kalman_algo"]) not in (0, 1) or o["heteroskedastic_filter"] or getattr(est, "_trend_expr", None) is not None:
            return None
        Q, ys, T, R, info = self._info(theta)
        if info:
            return None
        Q, Hm = est.covariances(theta)
        P0 = kalman.lyapunov_solver(est.model, T, R, Q, o)
        mm = T.shape[0]
        z = np.asarray(est._mf, int)
        pp = len(z)
        Z = np.zeros((pp, mm))
        Z[np.arange(pp), z] = 1.0
        const = ys[est._obs_decl]
        _, _, _, params = est.solve(theta)
        Y = est._observed(const, params)
        smpl = Y.shape[1]
        ktol = float(o["kalman_tol"])
        mt = _rl.mtimes
        rr = Q.shape[0]
        QQ = mt(mt(R, Q), R.T)                                   # QQ = R*Q*transpose(R)
        a = np.zeros(mm)                                          # a_initial = T*zeros
        P = P0.copy()
        H = np.asarray(Hm, float)
        vs, iFs, Ls = [], [], []
        for t in range(smpl):
            P = np.tril(P) + np.tril(P, -1).T                     # make sure P is symmetric
            v = Y[:, t] - mt(Z, a).ravel()                        # v = Y - ZZ*a
            F = mt(mt(Z, P), Z.T) + H                             # F = ZZ*P*ZZ' + H
            res = kalman._forecast_error_inverse(F, ktol, True)   # sig = sqrt(diag(F)); inv(F./(sig*sig'))./(sig*sig')
            if res is None:
                return None
            iF = res[1]
            PZI = mt(mt(P, Z.T), iF)                              # P*ZZ'*iF
            atilde = a + mt(PZI, v).ravel()
            K = mt(T, PZI)
            L = T - mt(K, Z)
            P = mt(mt(T, P), L, tb=True) + QQ                     # T*P*L' + QQ
            a = mt(T, atilde).ravel()
            vs.append(v)
            iFs.append(iF)
            Ls.append(L)
        r = np.zeros(mm)
        N = np.zeros((mm, mm))
        for t in range(smpl - 1, -1, -1):
            ZiF = mt(Z, iFs[t], ta=True)                          # ZZ'*iF
            r = mt(ZiF, vs[t]).ravel() + mt(Ls[t], r, ta=True).ravel()
            N = mt(ZiF, Z) + mt(mt(Ls[t], N, ta=True), Ls[t])
        r0 = mt(T, r, ta=True).ravel()                            # L0'*r(:,1)
        alphahat0 = np.zeros(mm) + mt(P0, r0).ravel()             # a0 + P0*r0
        N0 = mt(mt(T, N, ta=True), T)                             # L0'*N(:,:,1)*L0
        RQ = mt(R, Q)
        ptmp = np.block([[P0, RQ], [RQ.T, Q]])
        ntmp = np.zeros((mm + rr, mm + rr))
        ntmp[:mm, :mm] = N0
        V0 = ptmp - mt(mt(ptmp, ntmp), ptmp)
        sv, mf0 = self.state_var, self.mf0
        a0 = np.zeros(len(sv))
        a0[:] = alphahat0[mf0]
        return a0, V0[:mm, :mm][np.ix_(mf0, mf0)]

    # ------------------------------------------------------------------ draw_init_state_from_smoother.m
    def draw(self, init, xparam1, logpost0, r):
        """``[xparam1, logpost0, ~, ~, neval] = draw_init_state_from_smoother(init, ...)``: a Metropolis-Hastings draw of the
        initial states around the smoothed (or the previous) ones.  ``init``: ``True`` (initialisation: one draw, no
        acceptance step, the stationary covariance in place of the smoother's) or ``(False, n)`` / ``False`` (``n`` accepted draws,
        default 5).  ``r``: the random source (Dynare's global stream); ``logpost0``: the log posterior at ``xparam1``.
        Returns ``(xparam1, logpost0, neval)``."""
        self.n_calls["draw"] += 1
        est = self.est
        target = 5
        if not isinstance(init, (bool, np.bool_)):
            target = int(init[1])
            init = bool(init[0])
        if init:
            target = 1
        x = np.array(xparam1, float)
        neval = 0
        sv_, IB, mf0 = self.state_var, self.index, self.mf0
        ys0 = self.ys_of(x)
        ys_s = ys0[sv_]
        slb, sub = self.slb, self.sub
        sqrt_eps = math.sqrt(self.eps)
        store = x[IB].copy()                                   # store_endo_initial_state.values(dr.state_var)
        if init:
            # the Pstar and the zero smoothed state set here are only used by the OccBin smoother: for the linear one
            # (the only one ported) DsgeSmoother runs in either case and overwrites alphahat0 and state_uncertainty0
            Pstar, info = self.get_pstar(x)
            if info:
                return x, logpost0, neval
        alphahat0, V0 = self._smoothed_initial_state(x)
        U, sv = self._svd(0.5 * (V0 + V0.T))
        is_ = np.flatnonzero(sv > self.kalman_tol)
        if is_.size:
            X = np.diag(sv[is_])
            if _rl.exact():
                Rc, neg = _rl.chol(X)
                if neg:
                    raise InitStateError("chol: input matrix must be positive definite")
            else:
                Rc = np.linalg.cholesky(X).T
            S = Rc.T
        else:
            S = np.zeros((0, 0))
        rank = S.shape[1]
        U = U[:, is_]

        def clip(xp):
            if not (np.all(xp >= slb) and np.all(xp <= sub)):
                lo = xp < slb
                xp[lo] = slb[lo] + sqrt_eps
                hi = xp > sub
                xp[hi] = sub[hi] - sqrt_eps
            return xp

        def inside(xp):
            return bool(np.all(xp >= slb) and np.all(xp <= sub))

        logpost = lambda xp: est.log_posterior(xp, bounds=(self.mlb, self.mub))
        smooth_optimal = True
        logpostSMO = None
        if not init:
            xproposal = x.copy()
            xproposal[IB] = alphahat0 + ys_s                    # alphahat01(dr.state_var) + dr.ys(dr.state_var)
            xproposal = clip(xproposal)
            xcheck, icheck = self.set_init_state(xproposal, ys0)
            if icheck:
                xproposal = xcheck
            logpost1 = logpost(xproposal)
            neval += 1
            if logpost1 < logpost0:
                smooth_optimal = False
            logpostSMO = logpost1
            if not smooth_optimal:
                alphahat0 = store - ys_s                        # store_endo_initial_state.values - dr.ys
        naccepted = 0
        nattempts = 0
        while naccepted < target and nattempts < 10:
            niter = 0
            nattempts += 1
            while naccepted < target and niter < 20:
                niter += 1
                out_of_bounds = True
                icount = 0
                while out_of_bounds and icount < 10:
                    icount += 1
                    draw_base = np.asarray(r.randn(rank), float).reshape(-1) if rank else np.zeros(0)
                    if is_.size:
                        yhat = self._mtimes(self._mtimes(U, S), draw_base).ravel() + alphahat0
                    else:
                        yhat = alphahat0.copy()
                    xproposal = x.copy()
                    xproposal[IB] = ys_s + yhat
                    if inside(xproposal):
                        out_of_bounds = False
                if out_of_bounds:
                    xproposal = clip(xproposal)
                xcheck, icheck = self.set_init_state(xproposal, ys0)
                if icheck:
                    xproposal = xcheck
                if init:
                    naccepted = 1
                    x = xproposal
                    break
                lnrand = math.log(r.rand())
                logpost1 = logpost(xproposal)
                neval += 1
                if logpost1 < logpost0:
                    rr = logpost1 - logpost0
                    if logpost1 > -np.inf and lnrand < rr:
                        accepted = True
                        x = xproposal
                    else:
                        accepted = False
                        logpost1 = logpost0
                else:
                    x = xproposal
                    accepted = True
                if accepted:
                    logpost0 = logpost1
                    naccepted += 1
                    store = x[IB].copy()
                    if logpostSMO < logpost0:
                        smooth_optimal = False
                    if not smooth_optimal:
                        alphahat0 = store - ys_s
            if init:
                break
            if naccepted == 0:
                S = S * 0.66
        return x, logpost0, neval
